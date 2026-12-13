# MergeKit Workbench

A Linux workbench for merging, inspecting and testing language models. Start with an ordinary MergeKit YAML file, inspect the plan, run the merge, then examine the inputs and resolved parameters for each tensor in an offline report.

**Experimental.** The checkpoint tools have offline fixture coverage. Full Gemma 4 merges, Transformers reloads, vLLM serving and the browser workflow still need validation. Read [implementation status](STATUS.md) before budgeting GPU time.

## Install

Use Python 3.11 or 3.12 in a fresh virtual environment. The upstream package name and Python imports remain `mergekit`. Install either this fork or upstream in a given environment.

```bash
git clone https://github.com/DarkOcean6/mergekit-workbench.git
cd mergekit-workbench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
mergekit-ui
```

Open the full session URL from the terminal. The dashboard uses the standard library. The optional `.[gui,serve]` extra adds vLLM to this environment. A [separate vLLM environment](docs/workbench-hosting.md) helps keep GPU package versions independent.

## First merge

Place two compatible safetensors checkpoints in `./model-a` and `./model-b`, or edit [the example](examples/workbench/merge.yml) to use local paths or Hugging Face identifiers. Sign into gated repositories with `hf auth login`. Inspection can download weights into the Hub cache. Choose an empty output directory outside the sources.

```bash
mergekit-inspect examples/workbench/merge.yml
mergekit-yaml examples/workbench/merge.yml ./my-model --analysis detailed
mergekit-host ./my-model --gui
```

For a single command after setting up vLLM, use a fresh output path.

```bash
mergekit-yaml examples/workbench/merge.yml ./next-model --cuda --host
```

The CLI replaces the merge process before launching vLLM. For a GPU with limited memory, tune the serving budget separately. Use `mergekit-host --last` to reopen the last checkpoint that passed the CLI's safetensors checks.

## Explore

| Need | Entry point |
| --- | --- |
| Examine the plan without writing model weights | `mergekit-yaml config.yml ./out --dry-run` |
| Create a trusted Python method | `mergekit-methods template my_blend` |
| Inspect resolved weights, comparisons and execution | Open `my-model.merge-report/<run>/report.html` |
| Test a running local API | `mergekit-chat --prompt "Write an opening scene."` |
| Compare two models sequentially | `mergekit-compare ./model-a ./model-b --suite examples/workbench/roleplay.yml` |
| Replace just the selected tensors | [Tensor surgery examples](docs/workbench-experiments.md) |

See [methods, reports and Gemma checks](docs/workbench-merging.md), [RunPod and local hosting](docs/workbench-hosting.md), [experiments](docs/workbench-experiments.md) and [testing](STATUS.md).

## Privacy and scope

The dashboard and managed API listen on loopback. Treat the session URL as an operator credential. Anyone with access can run jobs and read local model information. Keep it out of screenshots. The launch terminal displays the CLI API key. Avoid capturing that terminal in shared logs.

Workbench disables supported Hugging Face and vLLM telemetry by default and adds no automatic model uploads. Downloads and installs use network access. Trusted plugins run Python with your permissions. Reports, exported conversations, test results and upstream-generated model cards can contain private identifiers and configuration. Review every file before sharing. Use `--no-write-model-card` to omit upstream card and YAML generation.

## Attribution

Based on [Arcee AI MergeKit](https://github.com/arcee-ai/mergekit), release v0.1.5. See the [upstream guide](UPSTREAM.md) for existing algorithms and syntax. Retains the upstream copyright notices and [LGPL-3.0-only license](LICENSE). Model weights are subject to their own licenses and access terms.
