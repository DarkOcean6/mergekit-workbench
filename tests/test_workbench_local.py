"""Offline, CPU-only checks. No model downloads or inference packages."""
import io
import json
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from mergekit.workbench import audit, compare, dashboard, serve, state
from mergekit.workbench.checkpoint import Checkpoint
from mergekit.workbench.surgery import run, digest

EMBED = "model.language_model.embed_tokens.weight"
MLP = "model.language_model.layers.0.mlp.up_proj.weight"
VISION = "model.vision_tower.layers.0.attn.weight"


def fixture(folder, value=1, tied=True, kind="gemma4", width=2):
    folder.mkdir()
    text = dict(vocab_size=3,hidden_size=width,num_hidden_layers=1,tie_word_embeddings=tied)
    (folder/"config.json").write_text(json.dumps(dict(model_type=kind,text_config=text)))
    header, buf = {}, bytearray()
    shapes = {EMBED:[3,width],MLP:[width,width],VISION:[1,1]}
    if not tied:
        shapes["lm_head.weight"] = [3,width]
    for name,(rows,cols) in shapes.items():
        start = len(buf)
        buf.extend(struct.pack("<f",value)*(rows*cols))
        header[name] = dict(dtype="F32",shape=[rows,cols],data_offsets=[start,len(buf)])
    raw = json.dumps(header).encode()
    raw += b" "*(-len(raw)%8)
    (folder/"model.safetensors").write_bytes(struct.pack("<Q",len(raw))+raw+buf)
    return folder


class Workbench(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = fixture(self.root/"base")
        self.donor = fixture(self.root/"donor",2,False)
        self.out = self.root/"out"
        self.cfg = {"operations":[dict(component="mlp",layers=[0],operation="replace")]}

    def test_replace(self):
        before = (self.base/"model.safetensors").read_bytes()
        report = run(self.base,[self.donor],self.cfg,self.out,True)
        result = Checkpoint(self.out)
        self.assertEqual(before,(self.base/"model.safetensors").read_bytes())
        for key in (EMBED,MLP,VISION):
            self.assertEqual(digest(result.tensors[key]),digest(Checkpoint(self.donor if key==MLP else self.base).tensors[key]))
        self.assertTrue(json.loads(Path(report).read_text())["shards"])

    def test_head(self):
        cfg = {"operations":[dict(component="lm_head",operation="replace")]}
        with self.assertRaises(ValueError):
            run(self.base,[self.donor],cfg,self.out)
        run(self.base,[self.donor],dict(cfg,head_policy="untie"),self.out)
        self.assertFalse(Checkpoint(self.out).tied)
        self.assertEqual(digest(Checkpoint(self.out).tensors["lm_head.weight"]),digest(Checkpoint(self.donor).tensors["lm_head.weight"]))

    def test_shape(self):
        bad = fixture(self.root/"bad",width=3)
        with self.assertRaises(ValueError):
            run(self.base,[bad],self.cfg,self.out)
        self.assertFalse(self.out.exists())

    def test_incompatible(self):
        with self.assertRaises(ValueError):
            Checkpoint(self.base).compatible(Checkpoint(self.donor))

    def test_unified(self):
        other = Checkpoint(fixture(self.root/"u",kind="gemma4_unified"))
        with self.assertRaises(ValueError):
            Checkpoint(self.base).compatible(other)

    def test_truncation(self):
        path = self.base/"model.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            Checkpoint(self.base)

    def test_bad_index(self):
        (self.base/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{MLP:"../other.safetensors"}}))
        with self.assertRaises(ValueError):
            Checkpoint(self.base)

    def test_dry_run(self):
        self.assertEqual(run(self.base,[self.donor],self.cfg,self.out,dry=True),[MLP])
        self.assertFalse(self.out.exists())

    def test_protect_original(self):
        with self.assertRaises(ValueError):
            run(self.base,[self.donor],self.cfg,self.base/"out")

    def test_audit(self):
        a = audit.Audit(self.root,"dtype: float32","basic")
        task = SimpleNamespace(output_weight=SimpleNamespace(name=MLP),method_name="linear",
            parameters={"normalize":True},input_parameters={"a":{"weight":0.7}})
        audit.local.operation = "merged"
        audit.local.metrics = {}
        a.tensor(task,{"a":1},SimpleNamespace(dtype="float32",shape=(2,2)))
        a.event("load",name="</script><script>alert(1)")
        a.finish("SUCCESS")
        self.assertEqual(json.loads((a.path/"parameters.json").read_text())[0]["per_input"]["a"]["weight"],.7)
        self.assertNotIn("</script><script>",(a.path/"report.html").read_text())

    def test_state(self):
        with patch.object(state,"STATE",self.root/"state"):
            state.remember(self.base)
            self.assertEqual(state.last(),self.base)

    def test_reject_flags(self):
        with patch("socket.socket"),patch("subprocess.check_output",return_value="test"),patch("subprocess.run",return_value=SimpleNamespace(returncode=0,stdout="--port --dtype")):
            with self.assertRaises(ValueError):
                serve.command(self.base,8001,{"trust-remote-code":True},"vllm")

    def test_http_requests(self):
        handler = dashboard.handler(dashboard.Console("",8000,{},None),"secret",7860)
        def send(key,origin):
            stream = io.BytesIO()
            raw = f"POST /init HTTP/1.0\r\nHost: 127.0.0.1:7860\r\nX-Session: {key}\r\nOrigin: {origin}\r\nContent-Length: 2\r\n\r\n{{}}"
            client = SimpleNamespace(makefile=lambda *_:io.BytesIO(raw.encode()),sendall=stream.write)
            handler(client,("127.0.0.1",123),None)
            return stream.getvalue()
        url = "http://127.0.0.1:7860"
        self.assertIn(b"403 Forbidden",send("bad",url))
        self.assertIn(b"403 Forbidden",send("secret","https://invalid.test"))
        self.assertIn(b"200 OK",send("secret",url))

    def test_http(self):
        try:
            http = ThreadingHTTPServer(("127.0.0.1",0),BaseHTTPRequestHandler)
        except PermissionError:
            self.skipTest("Loopback sockets prohibited")
        with http as server:
            port = server.server_port
            server.RequestHandlerClass = dashboard.handler(dashboard.Console("",8000,{},None),"secret",port)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                url = f"http://127.0.0.1:{port}"
                self.assertIn(b"MergeKit Workbench",urlopen(url).read())
                for key,origin in [("wrong",url),("secret","https://example.org")]:
                    with self.assertRaises(HTTPError) as e:
                        urlopen(Request(url+"/init",b"{}",{"Origin":origin,"X-Session":key}))
                    self.assertEqual(e.exception.code,403)
                data = urlopen(Request(url+"/init",b"{}",{"Origin":url,"X-Session":"secret"})).read()
                self.assertEqual(json.loads(data)["port"],8000)
            finally:
                server.shutdown()

    def test_auth(self):
        with patch.object(serve,"request",side_effect=[HTTPError("",401,"",{},None),io.BytesIO(b'{"data":[{"id":"served"}]}')]):
            self.assertEqual(serve.authenticate(8000,"key"),"served")
        with patch.object(serve,"request",return_value=io.BytesIO(b"{}")):
            with self.assertRaises(RuntimeError):
                serve.authenticate(8000,"key")

    def test_stream(self):
        data = b'data: {"choices":[{"delta":{"content":"one two"},"finish_reason":"stop"}]}\n' + b'data: {"usage":{"completion_tokens":2,"prompt_tokens":3},"choices":[]}\n'
        with patch.object(serve,"request",return_value=io.BytesIO(data)):
            result = serve.generate(8000,"test","m",[],{})
        self.assertEqual((result["words"],result["tokens"],result["context"]),(2,2,3))

    def test_compare(self):
        with patch.object(compare,"server") as srv,patch.object(compare,"generate",return_value={"text":"<script>"}):
            srv.return_value.__enter__.return_value = (None,"secret","model")
            rows = compare.compare(["a","b"],{"prompts":["hi"],"repeats":2},self.out)
        self.assertEqual([r["seed"] for r in rows],[42,43,42,43])
        self.assertNotIn("<script>",(self.out/"results.html").read_text())
