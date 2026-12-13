import argparse
import logging
import shutil
from pathlib import Path

from .checkpoint import Checkpoint


def inspect(config, options, output):
    from mergekit.merge import get_architecture_info, MergePlanner, LoaderCache, _model_out_config
    from mergekit.merge_methods import get
    method = get(config.merge_method)
    print("Method", method.spec.name)
    refs = list(config.referenced_models())
    known = {p.name for p in method.spec.parameters}
    for obj in [config, *(config.models or [])]:
        for key in (obj.parameters or {}):
            if key not in known:
                logging.warning("Parameter %r is not declared by %s", key, method.spec.name)
    checkpoints = []
    for ref in refs:
        if ref.lora:
            raise ValueError("Preflight needs materialized LoRA checkpoints")
        cp = Checkpoint(ref.local_path(options.transformers_cache))
        checkpoints.append(cp)
        print(ref, cp.cfg.get("model_type"), len(cp.tensors), "tensors, bytes", cp.size,
              "tied", cp.tied, "explicit head", cp.head)
    if config.models:
        for cp in checkpoints[1:]:
            checkpoints[0].compatible(cp, bool(config.tokenizer_source or config.tokenizer))
    arch = get_architecture_info(config, options)
    LoaderCache().setup(options=options)
    cfg = _model_out_config(config, arch, options.trust_remote_code)
    tasks = MergePlanner(config, arch, options=options, out_model_config=cfg).plan_to_disk(str(output))
    size = max(cp.size for cp in checkpoints)
    folder = Path(output).resolve().parent
    while not folder.exists():
        folder = folder.parent
    free = shutil.disk_usage(folder).free
    print("Output size estimate at input precision", size, "free bytes", free)
    if free < size:
        logging.warning("Free space below input checkpoint size")
    print("Plan built:", len(tasks), "targets. No numerical execution or model load test.")


def cli():
    from mergekit.scripts.run_yaml import main
    import sys
    main(args=[*sys.argv[1:],"./inspection-output","--dry-run"])
