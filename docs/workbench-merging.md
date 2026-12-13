# Preflight and inspection

The inspector reads safetensors headers and shard indexes, compares whole-model schemas, checks model contracts and runs the upstream planner. The disk estimate uses the largest input at its stored precision. Allow additional space for dtype expansion, scratch files, the Hub cache and reports. Planning cannot prove numerical stability or generation quality. Materialize LoRA inputs before inspection.

## Trusted methods

```bash
mergekit-methods template my_blend
mergekit-methods list
mergekit-methods inspect my_blend
mergekit-methods validate my_blend
```

The template goes into `~/.config/mergekit-workbench/custom_methods/`. Other choices are `mergekit/custom_methods/`, colon-separated `MERGEKIT_METHOD_PATH` or repeated `--method-dir` arguments on merge and method commands. Restart a long-running dashboard after editing a plugin. Never point these at a shared model download folder. The registry rejects duplicate names and logs import errors. Validation checks registration and spec structure. Test custom math separately.

Use the upstream `@merge_method` decorator with a typed TensorGroup or TensorBatch input and torch.Tensor return annotation. Declare an InputContract for model counts and base policy. Put author, version, formula and descriptions in a JSON-compatible WORKBENCH dictionary. Inside the method call `mergekit.workbench.audit.record_scalar(name, value)` or `record_model_stat(model_id, name, value)`. Avoid retaining tensor objects. The template computes a scaled arithmetic mean using FP32 accumulation.

## Reading a run

Each merge CLI run gets a unique directory beside its output. Override with `--report-dir PATH` or disable with `--no-report`. A failure after audit initialization leaves a failure summary. Invalid YAML and early path checks can fail before a report exists.

- Basic records input presence, shapes, method parameters, metadata, events and counts. Presence alone gives no contribution percentage.
- Detailed samples up to 65,536 equally spaced elements per comparable contiguous tensor. The recorded stride starts at element zero. Statistics describe the sample. Norms are unscaled.
- Exhaustive processes all comparable elements in chunks. Extra GPU synchronization and memory traffic can be expensive. Noncontiguous inputs or shape mismatches are marked unavailable.
- Cosine measures similarity. Delta cosine needs a loaded base and nonzero task vectors. Neither measures causal importance. Recorded method outputs precede the final storage cast.
- The HTML view filters tensor rows and execution events. Expand an event to navigate to recorded dependencies. Clear the search to return. Large reports may take time to open. Inspect JSONL for streaming analysis.
- The resolved YAML contains the parsed configuration. Per-tensor values are in parameters.json and tensor-analysis.jsonl. Parameter events include source scope and interpolation position.

## Gemma 4

Use whole-model inputs of the same variant. Workbench plans the observed tensor names for each layer independently, checks nested configuration, and rejects conflicting head metadata or unequal key sets. `--language-only-merge` requires an explicit base and preserves nonlanguage components using passthrough. The serving option `--language-model-only` has no effect on checkpoint contents.

For mixed tied and untied inputs, create an explicit untied checkpoint first. Refuse incompatible layer layouts even when shapes happen to match. Avoid tokenizer remapping with per-layer embeddings. Examine special tokens and chat templates manually. Matching inventories can share the same omissions. The checks do not reconstruct missing weights or establish expert ordering.

Configuration references for [31B](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json), [12B Unified](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json), [26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/main/config.json), [E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json) and [E2B](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json). Inspect the actual local index for every variant. No full-size index or model was validated during development.
