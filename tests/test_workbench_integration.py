"""Opt-in tests for real MergeKit and optional checkpoint generation."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from mergekit.workbench import plugins
from mergekit.workbench.checkpoint import Checkpoint
from mergekit.workbench.surgery import digest


class Integration(unittest.TestCase):
    def test_custom_method(self):
        import torch
        from mergekit.merge_methods import get, TensorGroup
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/"blend.py").write_text(plugins.TEMPLATE.replace("NAME","fixture_blend"))
            (directory/"broken.py").write_text("raise ImportError('test dependency')")
            (directory/"duplicate.py").write_text(plugins.TEMPLATE.replace("NAME","linear"))
            original = get("linear")
            plugins.discover([directory])
            self.assertIs(original,get("linear"))
            group = TensorGroup.from_tensors([torch.ones(4),torch.zeros(4)])
            actual, = get("fixture_blend")([group],parameters={"scale":2.0})
            torch.testing.assert_close(actual,torch.ones(4))

    def test_metric(self):
        import torch
        from mergekit.workbench.audit import stats
        a = torch.tensor([1.,0.,-1.])
        measured = stats(a,a,torch.zeros_like(a),True)
        self.assertEqual(measured["cosine"],1)
        self.assertEqual(measured["unchanged"],1)
        self.assertEqual(measured["delta_cosine"],1)

    @unittest.skipUnless(os.getenv("WORKBENCH_MODEL"),"Set WORKBENCH_MODEL to a local checkpoint")
    def test_identity(self):
        src = Checkpoint(os.environ["WORKBENCH_MODEL"])
        with tempfile.TemporaryDirectory(dir=os.getenv("WORKBENCH_TMP")) as tmp:
            root = Path(tmp)
            cfg = root/"identity.yml"
            cfg.write_text(yaml.safe_dump({"merge_method":"passthrough","models":[{"model":str(src.path)}]}))
            args = [sys.executable,"-m","mergekit.scripts.run_yaml",str(cfg)]
            env = dict(os.environ,XDG_STATE_HOME=tmp)
            subprocess.run([*args,str(root/"plan"),"--dry-run"],env=env,check=True)
            for mode in ["disabled","basic"]:
                target = root/mode
                options = ["--no-report"] if mode=="disabled" else ["--analysis","basic"]
                subprocess.run([*args,str(target),*options],env=env,check=True)
                cp = Checkpoint(target)
                src.compatible(cp)
                for name, tensor in src.tensors.items():
                    self.assertEqual(digest(tensor),digest(cp.tensors[name]),name)
            if os.getenv("WORKBENCH_GENERATE")=="1":
                import transformers
                tokenizer = transformers.AutoTokenizer.from_pretrained(target,local_files_only=True)
                cls = getattr(transformers,cp.cfg["architectures"][0])
                model = cls.from_pretrained(target,local_files_only=True,device_map="auto",dtype="auto")
                inputs = tokenizer("Write a short greeting",return_tensors="pt").to(model.device)
                result = model.generate(**inputs,max_new_tokens=16)
                self.assertGreater(result.shape[-1],inputs.input_ids.shape[-1])
            if os.getenv("WORKBENCH_SERVE")=="1":
                from mergekit.workbench.serve import generate, server
                if os.getenv("WORKBENCH_GENERATE")=="1":
                    del model,inputs,result
                    import gc
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                with server(target) as (_,key,name):
                    res = generate(8000,key,name,[dict(role="user",content="Say hello")],{"max_tokens":64})
                    self.assertTrue(res["text"])
