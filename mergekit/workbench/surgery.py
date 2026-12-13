"""Transactional safetensors surgery with bounded-memory raw tensor copying."""
import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from .checkpoint import Checkpoint, LAYER


def selected(name, op):
    if not any(k in op for k in ("name","component","regex","layers","layer_range")):
        raise ValueError("Each operation requires a selector")
    if "name" in op and name != op["name"]:
        return False
    if "regex" in op and not re.search(op["regex"], name):
        return False
    if "component" in op and "."+op["component"]+"." not in "."+name+".":
        return False
    match = LAYER.search(name)
    if "layers" in op and (not match or int(match[1]) not in op["layers"]):
        return False
    if "layer_range" in op and (not match or int(match[1]) not in range(*op["layer_range"])):
        return False
    return True


def digest(t):
    h = hashlib.sha256()
    for block in t.chunks():
        h.update(block)
    return h.hexdigest()


def transform(block, dtype, steps):
    if not steps:
        return block
    if all(kind == "replace" for kind, _, _, _ in steps):
        return next(steps[-1][2])
    import torch
    dt = {"F32":torch.float32,"F16":torch.float16,"BF16":torch.bfloat16,"F64":torch.float64}[dtype]
    def decode(buf):
        return torch.frombuffer(bytearray(buf),dtype=dt).to(torch.float64 if dt == torch.float64 else torch.float32)
    x = decode(block)
    for kind, amount, donor, ref in steps:
        if kind == "scale":
            x.mul_(amount)
        else:
            y = decode(next(donor))
            if kind == "replace":
                x = y
            elif kind == "interpolate":
                x.lerp_(y, amount)
            elif kind == "delta":
                x.add_(y - decode(next(ref)), alpha=amount)
    out = x.to(dt)
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite arithmetic result")
    return out.view(torch.uint8).numpy().tobytes()


def run(base, donor, cfg, output, verify=False, dry=False):
    src = Checkpoint(base)
    donors = [Checkpoint(p) for p in donor]
    dest = Path(output).resolve()
    if dest.exists() or any(dest.is_relative_to(cp.path) for cp in [src,*donors]):
        raise ValueError("Use a new directory outside all input checkpoints")
    inventory = dict(src.tensors)
    if cfg.get("head_policy") == "untie":
        if src.tied is not True or src.head or not src.embed:
            raise ValueError("Untie requires tied embeddings and no serialized head")
        inventory["lm_head.weight"] = inventory[src.embed]
        src.cfg["tie_word_embeddings"] = src.text["tie_word_embeddings"] = False
    elif cfg.get("head_policy","preserve") != "preserve":
        raise ValueError("Unknown head_policy")
    plan = defaultdict(list)
    for op in cfg["operations"]:
        unknown = set(op)-set("name component regex layers layer_range operation donor reference amount".split())
        if unknown:
            raise ValueError(f"Unknown fields {unknown}")
        names = [name for name in inventory if selected(name,op)]
        if not names:
            raise ValueError(f"No matching tensors for {op}. For tied heads set head_policy: untie.")
        kind = op["operation"]
        if kind not in ("replace","interpolate","scale","delta"):
            raise ValueError("Invalid operation")
        amount = 1 if kind == "replace" else float(op["amount"])
        if not math.isfinite(amount):
            raise ValueError("Nonfinite coefficient")
        for name in names:
            t = inventory[name]
            if kind != "replace" and t.dtype not in ("F16","F32","F64","BF16"):
                raise ValueError("Arithmetic requires floating tensors")
            def source(idx):
                if type(idx) is not int or not 0 <= idx < len(donors):
                    raise ValueError("Invalid donor number")
                item = donors[idx].tensors.get(name)
                if not item or (item.shape,item.dtype) != (t.shape,t.dtype):
                    raise ValueError(f"Missing or incompatible donor tensor {name}")
                return item
            d = source(op.get("donor",0)) if kind != "scale" else None
            ref = source(op["reference"]) if kind == "delta" else None
            plan[name].append((kind,amount,d,ref))
    if not plan:
        raise ValueError("Empty surgery plan")
    if dry:
        return sorted(plan)
    dest.parent.mkdir(parents=True, exist_ok=True)
    report = dest.with_name(dest.name+".surgery.json")
    if report.exists():
        raise FileExistsError(report)
    groups = defaultdict(list)
    for name,t in inventory.items():
        groups[t.file.name].append(name)
    mapping = {}
    audit = {"operations":cfg, "tensors":{}, "shards":{}}
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage = Path(td)/"model"
        stage.mkdir()
        for f in src.path.iterdir():
            if f.is_file() and f.suffix in (".json",".txt",".model",".jinja",".tiktoken") and not f.name.endswith(".index.json"):
                shutil.copyfile(f, stage/f.name)
        (stage/"config.json").write_text(json.dumps(src.cfg,indent=2))
        for i,names in enumerate(groups.values(),1):
            shard = "model.safetensors" if len(groups)==1 else f"model-{i:05d}-of-{len(groups):05d}.safetensors"
            header = {"__metadata__":{"format":"pt"}}
            pos = 0
            for name in names:
                t = inventory[name]
                mapping[name] = shard
                header[name] = dict(dtype=t.dtype, shape=t.shape, data_offsets=[pos,pos+t.size])
                pos += t.size
            data = json.dumps(header,separators=(",",":")).encode()
            data += b" " * (-len(data)%8)
            with (stage/shard).open("wb") as f:
                f.write(struct.pack("<Q",len(data))+data)
                for name in names:
                    t = inventory[name]
                    before,after = hashlib.sha256(),hashlib.sha256()
                    steps = [(k,a,d.chunks() if d else None,r.chunks() if r else None) for k,a,d,r in plan.get(name,[])]
                    for block in t.chunks():
                        before.update(block)
                        result = transform(block,t.dtype,steps)
                        after.update(result)
                        f.write(result)
                    audit["tensors"][name] = dict(before=before.hexdigest() if name in src.tensors else None,
                                                  after=after.hexdigest(), selected=bool(steps))
            if verify:
                h = hashlib.sha256()
                with (stage/shard).open("rb") as f:
                    for block in iter(lambda:f.read(4<<20),b""):
                        h.update(block)
                audit["shards"][shard] = h.hexdigest()
        index = dict(metadata={"total_size":sum(t.size for t in inventory.values())},weight_map=mapping)
        (stage/"model.safetensors.index.json").write_text(json.dumps(index,indent=2))
        result = Checkpoint(stage)
        if verify:
            for name,t in result.tensors.items():
                if digest(t) != audit["tensors"][name]["after"]:
                    raise ValueError(f"Readback failed: {name}")
        temp_report = Path(td)/"report"
        temp_report.write_text(json.dumps(audit,indent=2))
        stage.rename(dest)
        temp_report.rename(report)
    return str(report)


def cli():
    p = argparse.ArgumentParser()
    for key in ("base","output","config"):
        p.add_argument("--"+key, required=True)
    p.add_argument("--donor",action="append",default=[])
    p.add_argument("--verify",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    print(run(a.base,a.donor,yaml.safe_load(Path(a.config).read_text()),a.output,a.verify,a.dry))


if __name__ == "__main__":
    cli()
