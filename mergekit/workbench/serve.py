"""Managed local vLLM process and OpenAI-compatible streaming client."""
import argparse
import getpass
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .checkpoint import Checkpoint
from .state import last

FLAGS = {"max-model-len":int, "gpu-memory-utilization":float, "tensor-parallel-size":int,
         "pipeline-parallel-size":int, "max-num-seqs":int, "max-num-batched-tokens":int,
         "dtype":str, "kv-cache-dtype":str, "cpu-offload-gb":float, "quantization":str,
         "enable-prefix-caching":bool, "enable-chunked-prefill":bool, "speculative-config":str,
         "enforce-eager":bool, "language-model-only":bool, "reasoning-parser":str,
         "chat-template":str, "generation-config":str, "served-model-name":str, "attention-backend":str}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request(port,key,path,payload=None,timeout=5):
    req = urllib.request.Request(f"http://127.0.0.1:{int(port)}/v1/{path}",
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization":"Bearer "+key, "Content-Type":"application/json"})
    return urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(req,timeout=timeout)


def authenticate(port,key):
    try:
        with request(port,"wrong-"+secrets.token_hex(12),"models"):
            raise RuntimeError("Server permits invalid API credentials")
    except urllib.error.HTTPError as exc:
        if exc.code not in (401,403):
            raise
    with request(port,key,"models") as res:
        return json.load(res)["data"][0]["id"]


def generate(port,key,model,messages,settings,emit=None):
    if set(settings)-{"temperature","max_tokens","top_p","top_k","seed","repetition_penalty","stop","frequency_penalty","presence_penalty"}:
        raise ValueError("Unsupported sampling field")
    payload = dict(model=model,messages=messages,stream=True,stream_options={"include_usage":True},**settings)
    start = time.monotonic()
    first = finish = None
    usage = {}
    parts = []
    with request(port,key,"chat/completions",payload,600) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            line = raw[5:].strip()
            if line == b"[DONE]":
                break
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(item["error"])
            usage = item.get("usage") or usage
            for choice in item.get("choices",[]):
                finish = choice.get("finish_reason") or finish
                token = choice["delta"].get("content")
                if token:
                    first = first or time.monotonic()
                    parts.append(token)
                    if emit:
                        emit(token)
    if not finish:
        raise RuntimeError("Incomplete generation stream")
    elapsed = time.monotonic()-start
    answer = "".join(parts)
    words = answer.lower().split()
    grams = list(zip(words,words[1:],words[2:]))
    tokens = usage.get("completion_tokens")
    return dict(text=answer,words=len(words),tokens=tokens,finish=finish,seconds=elapsed,
        tokens_per_second=tokens/elapsed if tokens is not None else None,
        time_to_first_content=first-start if first else None,context=usage.get("prompt_tokens"),
        repeated_trigram_fraction=1-len(set(grams))/len(grams) if grams else None)


def gpu():
    if shutil.which("nvidia-smi"):
        try:
            return subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.used,memory.total,utilization.gpu",
                                             "--format=csv,noheader"],text=True,timeout=4).strip()
        except subprocess.SubprocessError:
            pass
    return "GPU readings unavailable"


def command(folder,port,options,executable):
    if not 1 <= int(port) <= 65535:
        raise ValueError("Invalid port")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",int(port)))
    cp = Checkpoint(folder)
    print("Architecture",cp.cfg.get("architectures"),gpu(),flush=True)
    version = subprocess.check_output([executable,"--version"],text=True,timeout=90)
    print("vLLM",version.strip(),flush=True)
    for flag in ("--help=all","--help"):
        help_result = subprocess.run([executable,"serve",flag],text=True,stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT,timeout=90)
        if not help_result.returncode and "--port" in help_result.stdout:
            break
    else:
        raise ValueError("Unable to verify vLLM serve flags")
    args = [executable,"serve",str(cp.path),"--host","127.0.0.1","--port",str(port)]
    for k,v in options.items():
        if k not in FLAGS or not re.search(r"--"+re.escape(k)+r"(?![\w-])",help_result.stdout):
            raise ValueError(f"Unsupported vLLM option: {k}")
        if FLAGS[k] is bool:
            if type(v) is not bool:
                raise ValueError(k)
            if v:
                args.append("--"+k)
        else:
            if str(v).startswith("-"):
                raise ValueError(k)
            args.append("--"+k+"="+str(FLAGS[k](v)))
    return args


def terminate(proc):
    try:
        os.killpg(proc.pid,signal.SIGTERM)
        proc.wait(timeout=12)
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        proc.wait()


@contextmanager
def server(folder,port=8000,options=None,executable=None,timeout=900,cancel=None):
    args = command(folder,port,options or {},executable or os.getenv("MERGEKIT_VLLM","vllm"))
    key = "mk-"+secrets.token_urlsafe(32)
    if cancel and cancel.is_set():
        raise InterruptedError("Start cancelled")
    proc = subprocess.Popen(args,env=dict(os.environ,VLLM_API_KEY=key),start_new_session=True)
    try:
        deadline = time.monotonic()+timeout
        while proc.poll() is None:
            if cancel and cancel.is_set():
                raise InterruptedError("Start cancelled")
            try:
                model = authenticate(port,key)
            except (OSError,ValueError,IndexError,KeyError):
                if time.monotonic() > deadline:
                    raise TimeoutError("vLLM readiness timed out")
                time.sleep(1)
                continue
            if proc.poll() is None:
                yield proc,key,model
                return
        raise RuntimeError(f"vLLM exited with code {proc.returncode}")
    finally:
        terminate(proc)


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("folder",nargs="?")
    p.add_argument("--last",action="store_true")
    p.add_argument("--gui",action="store_true")
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--preset")
    p.add_argument("--save-preset")
    p.add_argument("--vllm")
    for name,kind in FLAGS.items():
        p.add_argument("--"+name,**({"action":"store_true","default":None} if kind is bool else {"type":kind}))
    a = p.parse_args()
    if bool(a.folder)==a.last:
        p.error("Choose a model directory or --last")
    folder = last() if a.last else Path(a.folder)
    opts = json.loads(Path(a.preset).read_text()) if a.preset else {}
    opts.update({k.replace("_","-"):v for k,v in vars(a).items() if k.replace("_","-") in FLAGS and v is not None})
    if set(opts)-FLAGS.keys():
        p.error("Unknown preset options")
    if a.save_preset:
        with open(a.save_preset,"x") as f:
            json.dump(opts,f,indent=2)
    if a.gui:
        from .dashboard import run
        return run(str(folder),a.port,opts,a.vllm,auto=True)
    signal.signal(signal.SIGTERM, lambda *_:exit_server())
    with server(folder,a.port,opts,a.vllm) as (proc,key,model):
        print(f"READY {model}\nhttp://127.0.0.1:{a.port}/v1\nAPI key {key}\n"
              f"ssh -N -L {a.port}:127.0.0.1:{a.port} -p YOUR_SSH_PORT root@YOUR_POD_IP",flush=True)
        if proc.wait():
            raise SystemExit("Server stopped unexpectedly")


def exit_server():
    raise SystemExit(143)


def chat():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt")
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--settings",default="{}")
    a = p.parse_args()
    key = os.getenv("MERGEKIT_API_KEY") or getpass.getpass("Local API key: ")
    model = authenticate(a.port,key)
    history = []
    while True:
        prompt = a.prompt or input("You > ")
        if prompt == "/exit":
            break
        history.append(dict(role="user",content=prompt))
        result = generate(a.port,key,model,history,json.loads(a.settings),lambda s: print(s,end="",flush=True))
        history.append(dict(role="assistant",content=result.pop("text")))
        print("\n",result)
        if a.prompt:
            break


if __name__ == "__main__":
    cli()
