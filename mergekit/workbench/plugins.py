"""Only load local Python sources explicitly trusted by the operator."""
import argparse
import importlib.util
import logging
import os
import sys
import threading
from pathlib import Path

USER = Path.home() / ".config/mergekit-workbench/custom_methods"
seen = set()
metadata = {}
lock = threading.RLock()


def discover(extra=()):
    from mergekit.merge_methods import registry
    paths = [Path(__file__).resolve().parents[1] / "custom_methods", USER]
    paths.extend(filter(None, os.getenv("MERGEKIT_METHOD_PATH", "").split(os.pathsep)))
    with lock:
        for directory in [*paths, *extra]:
            for file in sorted(Path(directory).expanduser().glob("*.py")):
                if file.name.startswith("_") or file.is_symlink() or file in seen:
                    continue
                seen.add(file)
                before = registry._METHODS.copy()
                key = f"_workbench_{len(seen)}"
                try:
                    spec = importlib.util.spec_from_file_location(key, file)
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[key] = mod
                    spec.loader.exec_module(mod)
                    for obj in vars(mod).values():
                        if isinstance(obj, registry.MergeMethod) and not any(
                            obj is other for other in registry._METHODS.values()
                        ):
                            registry.register(obj)
                    names = registry._METHODS.keys() - before.keys()
                    if not names:
                        raise ValueError("Expected a MergeKit method or register() call")
                    for name in names:
                        metadata[name] = getattr(mod, "WORKBENCH", {})
                except (Exception, SystemExit) as exc:
                    registry._METHODS.clear()
                    registry._METHODS.update(before)
                    sys.modules.pop(key, None)
                    logging.warning("Ignoring plugin %s (%s): %s", file, type(exc).__name__, exc)


TEMPLATE = '''"""Multiply the mean input tensor by a configurable factor."""
import torch
from mergekit.merge_methods import merge_method, TensorGroup
from mergekit.workbench.audit import record_scalar

WORKBENCH = {"formula": "scale × mean(inputs)", "version": "1.0",
             "description": "Scale increases the amplitude of the input mean."}

@merge_method(name="NAME")
def blend(group: TensorGroup, scale: float = 1.0) -> torch.Tensor:
    record_scalar("effective_scale", scale)
    total = torch.zeros_like(group.tensors[0], dtype=torch.float32)
    for tensor in group.tensors:
        total.add_(tensor.float())
    return total.mul_(scale / len(group.entries)).to(group.tensors[0].dtype)
'''


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["list", "inspect", "validate", "template"])
    p.add_argument("name", nargs="?")
    p.add_argument("--method-dir", action="append", default=[])
    a = p.parse_args()
    if a.action != "list" and not (a.name and a.name.isidentifier()):
        p.error("Provide a method identifier")
    if a.action == "template":
        folder = Path(a.method_dir[0]) if a.method_dir else USER
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / (a.name + ".py")).open("x") as f:
            f.write(TEMPLATE.replace("NAME", a.name))
            print(f.name)
        return
    from mergekit.merge_methods import get, registered_methods
    discover(a.method_dir)
    if a.action == "list":
        print(*sorted(m.spec.name for m in registered_methods()), sep="\n")
        return
    method = get(a.name)
    print(method.spec, metadata.get(a.name, {}))
    if a.action == "validate":
        from mergekit.merge_methods.base import MergeMethodSpec
        if not isinstance(method.spec, MergeMethodSpec):
            p.error("Invalid method spec")
        print("Registration and method spec OK. Numerical behavior requires a fixture.")
