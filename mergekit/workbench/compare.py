import argparse
import csv
import html
import json
from pathlib import Path

import yaml

from .serve import generate, server


def compare(models,suite,output,port=8000,executable=None):
    if int(suite.get("repeats",1)) < 1:
        raise ValueError("repeats must be positive")
    if len(models)<2 or not suite["prompts"]:
        raise ValueError("Choose at least two models and a nonempty prompt list")
    folder = Path(output)
    folder.mkdir(parents=True,exist_ok=False)
    rows = []
    (folder/"suite.json").write_text(json.dumps(suite,indent=2))
    with (folder/"results.jsonl").open("w") as log:
        for path in models:
            with server(path,port,suite.get("hosting"),executable) as (_,key,model):
                for prompt in suite["prompts"]:
                    messages = [dict(role="user",content=prompt)] if isinstance(prompt,str) else prompt
                    for trial in range(int(suite.get("repeats",1))):
                        settings = dict(suite.get("settings",{}))
                        settings["seed"] = int(settings.get("seed",42))+trial
                        result = generate(port,key,model,messages,settings)
                        row = dict(model=str(path),prompt=json.dumps(messages),seed=settings["seed"],rating="",**result)
                        rows.append(row)
                        print(json.dumps(row), file=log,flush=True)
    (folder/"results.json").write_text(json.dumps(rows,indent=2))
    with (folder/"results.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:"'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v for k,v in row.items()})
    (folder/"results.html").write_text("<meta charset=utf-8><style>pre{white-space:pre-wrap}body{max-width:80rem;margin:auto;font:16px system-ui}</style><h1>Model comparison</h1>"+
        "".join("<h2>"+html.escape(row["model"])+"</h2><pre>"+html.escape(json.dumps({k:v for k,v in row.items() if k!="text"},indent=2))+"</pre><p style='white-space:pre-wrap'>"+html.escape(row["text"])+"</p>" for row in rows))
    return rows


def cli():
    import signal
    from .serve import exit_server
    signal.signal(signal.SIGTERM, lambda *_:exit_server())
    p = argparse.ArgumentParser()
    p.add_argument("models",nargs="+")
    p.add_argument("--suite",required=True)
    p.add_argument("--output",default="comparison")
    p.add_argument("--port",type=int,default=8000)
    a = p.parse_args()
    compare(a.models,yaml.safe_load(Path(a.suite).read_text()),a.output,a.port)


if __name__ == "__main__":
    cli()
