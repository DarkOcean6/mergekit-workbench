# MergeKit Workbench implementation status

Experimental build. The initial development environment provided Python 3.12 and PyYAML. It did not provide PyTorch, pip, an accessible GPU, outbound shell networking or permission to bind local sockets. The checks below distinguish code paths exercised here from those needing a separate environment.

| Area | Evidence and limits |
| --- | --- |
| Baseline | Source snapshot verified against MergeKit v0.1.5. Existing merge kernels retained. Upstream regression suite pending. |
| Plugins | Trusted directory discovery, decorator support, typed method specs, template and import isolation implemented. Numerical plugin tests require Torch. Device and architecture constraints from custom metadata are not automatically enforced. |
| Reports | Offline HTML, CSV and JSON generation tested on a fixture. Dependency navigation, resolved settings and similarity metrics need full pipeline tests. No causal attribution. No guarantee for distributed tracing. |
| Preflight | Safetensors inventory, path, size and mismatch checks exercised locally. Plan construction needs upstream dependencies. Estimation excludes temporary allocations and cache. |
| Gemma 4 31B | Dense inventory planner, language-only policy, explicit head checks. Full model unverified. |
| Gemma 4 12B Unified | Distinct model type checked with a synthetic fixture. Actual layout, tokenizer union and reload unverified. |
| Gemma 4 26B-A4B | Equal-layout planning only. Expert ordering, router behavior, conversion and generation unverified. |
| Gemma 4 E4B and E2B | Whole-model planning only. Per-layer vocabulary remapping blocked. Both unverified. |
| Surgery | Direct replacement, untie, dry run, byte preservation, readback and failure cases tested. Arithmetic modes need Torch. |
| Hosting and comparison | Mocked authentication, streaming and sequential result export tests passed. Actual vLLM startup, GPU release and inference pending. Supported options use a fixed allowlist checked against installed help. |
| Dashboard | In-memory request authorization and JavaScript syntax checked. Live socket test skipped here. Browser interaction, live streaming in the panel, historical browsing and visual graph layout remain incomplete. |
| Dependencies | Upstream constraints in pyproject.toml include Torch 2+, Transformers 5.x and safetensors 0.5.2 to below 1. No validated CUDA, Hub or vLLM version matrix. Use isolated environments. |

## Repeatable checks

```bash
python3 -m unittest discover -s tests -p test_workbench_local.py -v
python3 -m pip install -e '.[test]'
python3 -m pytest tests/test_workbench_integration.py
python3 -m pytest tests
```

The first command ran 17 tests locally. Sixteen passed and the live socket test was skipped. Compilation of package and test sources passed. A five-run direct transplant with readback of a 16,801,796-byte synthetic F32 checkpoint took a median 0.03839 seconds on the local filesystem. This small cached test does not predict full-model throughput. No upstream merge overhead or GPU figures have been measured.

For a real local checkpoint reserve space for two copies. The optional test plans a passthrough, compares each tensor hash against the source with diagnostics disabled and enabled, then optionally loads the result and generates text. Pick a model with a compatible tokenizer and chat template. The serving check uses the configured vLLM executable.

```bash
WORKBENCH_MODEL=./local-model WORKBENCH_TMP=./scratch \
WORKBENCH_GENERATE=1 WORKBENCH_SERVE=1 \
python3 -m pytest tests/test_workbench_integration.py -k identity -s
```

Create the scratch directory first. For an overhead comparison install upstream separately and run a deterministic, compatible configuration. Timing includes CLI startup, planning and disk writes. The harness checks tensor hashes outside the timed region.

```bash
python examples/workbench/benchmark.py examples/workbench/merge.yml \
  --upstream /path/to/upstream-venv/bin/mergekit-yaml --trials 3
```

## Changed files

The following paths comprise the Workbench additions and integration changes relative to v0.1.5, excluding upstream updates.
- `README.md`
- `STATUS.md`
- `UPSTREAM.md`
- `docs/workbench-experiments.md`
- `docs/workbench-hosting.md`
- `docs/workbench-merging.md`
- `examples/workbench/benchmark.py`
- `examples/workbench/merge.yml`
- `examples/workbench/recall.py`
- `examples/workbench/roleplay.yml`
- `examples/workbench/surgery.yml`
- `mergekit/__init__.py`
- `mergekit/architecture/__init__.py`
- `mergekit/custom_methods/__init__.py`
- `mergekit/graph.py`
- `mergekit/merge_methods/registry.py`
- `mergekit/merge_methods/task_adapter.py`
- `mergekit/options.py`
- `mergekit/parameter_resolver.py`
- `mergekit/plan.py`
- `mergekit/scripts/run_yaml.py`
- `mergekit/workbench/__init__.py`
- `mergekit/workbench/audit.py`
- `mergekit/workbench/checkpoint.py`
- `mergekit/workbench/compare.py`
- `mergekit/workbench/dashboard.py`
- `mergekit/workbench/gemma.py`
- `mergekit/workbench/inspect_model.py`
- `mergekit/workbench/panel.html`
- `mergekit/workbench/plugins.py`
- `mergekit/workbench/serve.py`
- `mergekit/workbench/state.py`
- `mergekit/workbench/surgery.py`
- `pyproject.toml`
- `tests/test_workbench_integration.py`
- `tests/test_workbench_local.py`
