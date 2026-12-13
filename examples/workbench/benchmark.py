"""Compare independent upstream and Workbench installations on the same local YAML."""
import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from mergekit.workbench.checkpoint import Checkpoint
from mergekit.workbench.surgery import digest

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--upstream",required=True,help="Absolute path to upstream mergekit-yaml")
p.add_argument("--trials",type=int,default=3)
p.add_argument("--temp",default=".")
a = p.parse_args()
times = {"upstream":[],"basic":[]}
reference = None
for trial in range(a.trials):
    for mode in list(times)[::(-1 if trial%2 else 1)]:
        with tempfile.TemporaryDirectory(dir=a.temp) as folder:
            target = Path(folder)/"output"
            command = a.upstream if mode=="upstream" else "mergekit-yaml"
            start = time.perf_counter()
            subprocess.run([command,a.config,str(target)],check=True,env=dict(os.environ,XDG_STATE_HOME=folder))
            times[mode].append(time.perf_counter()-start)
            hashes = {k:digest(v) for k,v in Checkpoint(target).tensors.items()}
            if reference is not None and reference!=hashes:
                raise RuntimeError("Output hashes differ. Use deterministic settings and check input order.")
            reference = hashes
overhead = statistics.median(times["basic"])/statistics.median(times["upstream"])-1
print(json.dumps(dict(seconds=times,median_overhead_percent=100*overhead)))
