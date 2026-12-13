"""Streaming merge telemetry. No tensor references survive the task."""
import csv
import json
import math
import re
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

active = None
local = threading.local()


def record_scalar(name, value):
    if active and hasattr(local, "metrics"):
        local.metrics[name] = float(value)


def record_model_stat(model_id, name, value):
    record_scalar(f"{model_id}/{name}", value)


def plain(obj):
    if hasattr(obj, "items"):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(x) for x in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, (float, int, str, bool, type(None))):
        return obj
    return str(obj)


def stats(output, source, base, exhaustive):
    import torch
    # Deterministic striding for detailed reports. Bound temporary tensors.
    size = output.numel()
    stride = 1 if exhaustive else max(1, math.ceil(size / 65536))
    sums = Counter()
    if output.shape != source.shape or not output.is_contiguous() or not source.is_contiguous():
        return {"unavailable": "different shapes or noncontiguous tensor"}
    x, y = output.view(-1)[::stride], source.view(-1)[::stride]
    b = base.view(-1)[::stride] if base is not None and base.is_contiguous() and base.shape == output.shape else None
    peak = 0
    for i in range(0, len(x), 65536):
        sl = slice(i, i + 65536)
        u, v = x[sl].float(), y[sl].float()
        d = u - v
        terms = dict(xx=u.square(), yy=v.square(), xy=u*v, diff=d.square(),
                     identical=u == v, same_sign=u.sign() == v.sign(), zeros=u == 0,
                     bad=~torch.isfinite(u), absolute=u.abs(), total=u)
        if b is not None:
            m, n = u - b[sl].float(), v - b[sl].float()
            terms.update(mm=m.square(), nn=n.square(), mn=m*n)
        sums.update({k: t.sum().item() for k, t in terms.items()})
        peak = max(peak, d.abs().max().item())
    def ratio(n, d):
        return n/d if d else None
    N = max(1, len(x))
    return dict(stride=stride, observations=len(x), cosine=ratio(sums["xy"], math.sqrt(sums["xx"]*sums["yy"])),
                delta_cosine=ratio(sums["mn"], math.sqrt(sums["mm"]*sums["nn"])),
                relative_distance=ratio(math.sqrt(sums["diff"]), math.sqrt(sums["yy"])),
                unchanged=sums["identical"]/N, sign_agreement=sums["same_sign"]/N,
                output_nonfinite=sums["bad"], sparsity=sums["zeros"]/N, max_abs_diff=peak,
                l1=sums["absolute"], l2=math.sqrt(sums["xx"]), rms=math.sqrt(sums["xx"]/N),
                mean=sums["total"]/N, std=math.sqrt(max(0,sums["xx"]/N-(sums["total"]/N)**2)))


class Audit:
    def __init__(self, root, source, level):
        self.path = Path(root) / (time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10])
        self.path.mkdir(mode=0o700, parents=True)
        self.start = time.monotonic()
        self.level = level
        self.lock = threading.Lock()
        self.layers = Counter()
        (self.path / "original-config.yml").write_text(source)
        self.streams = {name:(self.path/name).open("w",buffering=65536)
                        for name in ("tensor-analysis.jsonl","execution.jsonl")}

    def append(self, file, row):
        with self.lock:
            f = self.streams[file]
            print(json.dumps(plain(row), allow_nan=False), file=f)

    def event(self, kind, **info):
        self.append("execution.jsonl", dict(operation=kind, elapsed=time.monotonic()-self.start, **info))

    def tensor(self, task, inputs, result):
        name = task.output_weight.name
        match = re.search(r"(?:layers|blocks)\.(\d+)\.", name)
        layer = match[1] if match else "other"
        sources = {}
        for model, tensor in inputs.items():
            if tensor is None:
                continue
            details = {}
            if result is not None and self.level != "basic":
                details = stats(result, tensor, inputs.get(task.base_model), self.level == "exhaustive")
            sources[str(model)] = details
            with self.lock:
                self.layers[layer, str(model)] += 1
        self.append("tensor-analysis.jsonl", dict(name=name, layer=layer, method=task.method_name,
            operation=local.operation, inputs=sources, parameters=task.parameters,
            per_input=task.input_parameters, diagnostics=local.metrics,
            dtype=str(result.dtype) if result is not None else None,
            shape=list(result.shape) if result is not None else None))

    def finish(self, status):
        for stream in self.streams.values():
            stream.close()
        summary = f"{status} | {self.level} | {time.monotonic()-self.start:.2f} seconds"
        (self.path / "summary.txt").write_text(summary)
        with (self.path / "layer-summary.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["layer", "input", "tensors_present"])
            for (layer, model), count in self.layers.items():
                writer.writerow([layer, model, count])
        with (self.path / "report.html").open("w") as html, (self.path / "parameters.json").open("w") as params:
            print(PAGE, file=html)
            print("document.querySelector('h2').textContent="+json.dumps(summary)+";", file=html)
            params.write("[")
            for file in ["tensor-analysis.jsonl", "execution.jsonl"]:
                with (self.path / file).open() as rows:
                    for i, line in enumerate(rows):
                        if file.startswith("tensor"):
                            r = json.loads(line)
                            if i:
                                params.write(",")
                            json.dump({k:r[k] for k in ("name","parameters","per_input","diagnostics")}, params)
                        html.write("data.push("+line.strip().replace("<", "\\u003c")+");\n")
            params.write("]")
            print("draw()</script>", file=html)
        print("Audit", self.path / "report.html")


PAGE = """<!doctype html><meta charset=utf-8><title>MergeKit Workbench</title>
<style>body{background:#101924;color:#edf5ff;font:16px system-ui;margin:4%}input,button,select{padding:10px;background:#213047;color:white;border:1px solid #567}button{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{padding:8px;border-bottom:1px solid #345}b{padding:4px;display:inline-block;margin:2px}</style>
<h1>MergeKit Workbench</h1><h2></h2>
<p>Input presence and cosine similarity do not measure causal contribution. Detailed metrics cover strided samples. Expand a row for its inputs and parameters.</p>
<input placeholder="Filter names, methods, layers" id=q oninput="page=0;draw()">
<select id=mode onchange="page=0;draw()"><option>Tensor</option><option>Execution</option></select>
<button onclick="page=Math.max(0,page-1);draw()">Previous</button>
<button onclick="if((page+1)*100<count)page++;draw()">Next</button><span id=total></span><main></main>
<script>const data=[];let page=0,count=0;
function draw(){const m=document.querySelector('main');m.replaceChildren();
let rows=data.filter(r=>(!!r.inputs===(mode.value==='Tensor'))&&JSON.stringify(r).toLowerCase().includes(q.value.toLowerCase()));
count=rows.length;total.textContent=' '+count+' rows · page '+(page+1);
for(const r of rows.slice(page*100,page*100+100)){let d=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('pre');
s.textContent=[r.node,r.operation,r.name,r.method].filter(Boolean).join(' · ');
for(const [name,v] of Object.entries(r.inputs||{})){let t=document.createElement('b');t.textContent=name+(typeof v.cosine==='number'?' '+v.cosine.toFixed(5):'');
if(typeof v.cosine==='number')t.style.background='hsl('+((1+v.cosine)*85)+' 55% 26%)';s.append(t)}
for(const [key,id] of Object.entries(r.dependencies||{})){
let link=document.createElement('button');link.textContent=key+' → '+id;
link.onclick=()=>{q.value='"node":'+JSON.stringify(id);page=0;draw()};d.append(link)}
p.textContent=JSON.stringify(r,null,2);d.append(s,p);m.append(d)}}
"""
