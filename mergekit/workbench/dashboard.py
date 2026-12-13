"""Loopback operator console. Treat the session URL like a shell credential."""
import argparse
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

from . import serve
from .state import last


def redact(text):
    return re.sub(r"(?:hf_|mk-)[A-Za-z0-9_-]{8,}", "[redacted]", text)


class Console:
    def __init__(self, folder, port, opts, exe):
        self.folder, self.port, self.opts, self.exe = folder, port, opts, exe
        self.logs = deque(maxlen=300)
        self.lock = threading.RLock()
        self.worker = self.proc = self.session = None
        self.cancel = threading.Event()
        self.status = "Idle"
        self.methods = None
        self.report = None

    def background(self, label, fn):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("Stop the current task first")
            self.cancel.clear()
            self.status = label
            def job():
                try:
                    fn()
                    self.status = "Stopped" if self.cancel.is_set() else "Finished"
                except Exception as exc:
                    self.logs.append(redact(str(exc)))
                    self.status = "Failed"
                finally:
                    self.session = self.proc = None
            self.worker = threading.Thread(target=job,daemon=True)
            self.worker.start()

    def stop(self):
        self.cancel.set()
        if self.proc and self.proc.poll() is None:
            serve.terminate(self.proc)

    def host(self, folder, opts):
        def start():
            with serve.server(folder,self.port,opts,self.exe,cancel=self.cancel) as session:
                self.session = session
                self.status = "Ready"
                while not self.cancel.wait(.5):
                    if session[0].poll() is not None:
                        raise RuntimeError("Server exited")
        self.background("Starting vLLM",start)

    def launch(self, action, body):
        def job():
            with tempfile.TemporaryDirectory() as td:
                source = Path(td)/"config.yml"
                source.write_text(body["yaml"])
                target = str(Path(body["output"]).resolve())
                if action in ("merge","inspect"):
                    args = ["mergekit.scripts.run_yaml",str(source),target,"--analysis",body["analysis"]]
                    if action=="inspect":
                        args.append("--dry-run")
                    if body.get("language"):
                        args.append("--language-only-merge")
                    if body.get("cuda"):
                        args.append("--cuda")
                elif action=="surgery":
                    args = ["mergekit.workbench.surgery","--config",str(source),"--output",target,
                            "--base",str(Path(body["base"]).resolve()),"--verify"]
                    for path in body["models"]:
                        args.extend(["--donor",str(Path(path).resolve())])
                    if body.get("dry"):
                        args.append("--dry-run")
                else:
                    args = ["mergekit.workbench.compare","--suite",str(source),"--output",target,
                            "--port",str(self.port),*[str(Path(p).resolve()) for p in body["models"]]]
                env = os.environ.copy()
                if self.exe:
                    env["MERGEKIT_VLLM"] = self.exe
                self.proc = subprocess.Popen([sys.executable,"-u","-m",*args],stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,start_new_session=True,text=True,errors="replace",env=env)
                if self.cancel.is_set():
                    self.stop()
                for line in self.proc.stdout:
                    self.logs.append(redact(line.rstrip()[:2500]))
                if self.proc.wait() and not self.cancel.is_set():
                    raise RuntimeError("Task exited unsuccessfully")
                if action=="merge" and not self.cancel.is_set():
                    self.report = max(Path(target+".merge-report").glob("*/report.html"),key=lambda f:f.stat().st_mtime_ns)
        self.background(action.title(),job)

    def action(self, name, b):
        if name=="init":
            return dict(folder=self.folder,port=self.port,opts=self.opts)
        if name=="methods":
            from mergekit.merge_methods import registered_methods
            return {m.spec.name:[dict(name=p.name,scope=p.scope.value,required=p.required,
                default=None if p.required else str(p.default),kind=str(p.value_type)) for p in m.spec.parameters]
                for m in registered_methods()}
        if name=="state":
            try:
                recent = str(last())
            except OSError:
                recent = ""
            mem = [x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")] if Path("/proc/meminfo").exists() else []
            return dict(status=self.status,logs=list(self.logs),gpu=serve.gpu(),last=recent,
                        load=os.getloadavg()[0],memory=" ".join(mem),free=shutil.disk_usage(".").free)
        if name=="stop":
            self.stop()
        elif name=="host":
            self.host(b["folder"],b["opts"])
        elif name in ("inspect","merge","compare","surgery"):
            self.launch(name,b)
        elif name=="report" and self.report:
            return self.report.read_text()
        elif name=="build":
            cfg = yaml.safe_load(b["yaml"]) or {}
            cfg.update(merge_method=b["method"],models=[dict(model=m) for m in b["models"]])
            if b["base"]:
                cfg["base_model"] = b["base"]
            else:
                cfg.pop("base_model",None)
            cfg["parameters"] = {}
            for field in b["fields"]:
                if field["value"]:
                    val = yaml.safe_load(field["value"])
                    if field["scope"]=="shared":
                        cfg["parameters"][field["name"]] = val
                    else:
                        if not isinstance(val,list) or len(val)!=len(cfg["models"]):
                            raise ValueError("Use one YAML list entry per model")
                        for m,v in zip(cfg["models"],val):
                            if v is not None:
                                m.setdefault("parameters",{})[field["name"]] = v
            return yaml.safe_dump(cfg,sort_keys=False)
        elif name in ("key","chat") and self.session:
            _,key,model = self.session
            if name=="key":
                return key
            return serve.generate(self.port,key,model,b["messages"],b["settings"])
        else:
            raise ValueError("Unavailable action or server")
        return {}


def handler(console,token,port):
    host = f"127.0.0.1:{port}"
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def reply(self,code,value,mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type",mime+"; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Security-Policy","default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("Referrer-Policy","no-referrer")
            self.end_headers()
            self.wfile.write(value.encode())

        def do_GET(self):
            if self.path!="/" or self.headers.get("Host")!=host:
                return self.send_error(403)
            self.reply(200,Path(__file__).with_name("panel.html").read_text(),"text/html")

        def do_POST(self):
            if (self.headers.get("Host")!=host or self.headers.get("Origin")!="http://"+host
                    or not secrets.compare_digest(self.headers.get("X-Session",""),token)):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length","0"))
                if not 0 < size <= 2_000_000:
                    raise ValueError("Invalid body size")
                data = console.action(self.path[1:],json.loads(self.rfile.read(size)))
                self.reply(200,json.dumps(data))
            except Exception as e:
                self.reply(400,json.dumps(redact(str(e))))
    return Handler


def run(folder="",port=8000,opts=None,exe=None,auto=False,ui=7860):
    console = Console(folder,port,opts or {},exe)
    token = secrets.token_urlsafe(32)
    with ThreadingHTTPServer(("127.0.0.1",ui),handler(console,token,ui)) as http:
        print(f"http://127.0.0.1:{ui}/#{token}\nssh -N -L {port}:127.0.0.1:{port} -L {ui}:127.0.0.1:{ui} -p YOUR_SSH_PORT root@YOUR_POD_IP",flush=True)
        signal.signal(signal.SIGTERM,lambda *_:serve.exit_server())
        try:
            if auto:
                console.host(folder,opts)
            http.serve_forever()
        finally:
            console.stop()
            if console.worker:
                console.worker.join(20)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("model",nargs="?",default="")
    p.add_argument("--port",type=int,default=7860)
    p.add_argument("--api-port",type=int,default=8000)
    a = p.parse_args()
    run(a.model,a.api_port,ui=a.port)


if __name__ == "__main__":
    cli()
