# Tensor surgery and comparison

## Replace two components

```bash
mergekit-transplant --base ./model-a --donor ./model-b \
  --config examples/workbench/surgery.yml --output ./modified --dry-run
mergekit-transplant --base ./model-a --donor ./model-b \
  --config examples/workbench/surgery.yml --output ./modified --verify
```

Inspect the dry run carefully. Component names can occur in vision as well as language layers. Combine selectors with a regex to narrow them. Layers are zero-based. A range excludes its end. Operations apply in order. Repeated donor flags are numbered from zero. Source and destination tensor shapes and dtypes must match. Cross-check token IDs and expert order independently.

```yaml
operations:
  - {component: mlp, regex: 'language_model', layer_range: [14, 18], operation: interpolate, amount: 0.3}
  - {name: model.language_model.layers.25.self_attn.v_proj.weight, operation: delta, donor: 0, reference: 1, amount: 0.2}
  - {component: input_layernorm, layers: [15], operation: scale, amount: 0.98}
```

Interpolation computes current + amount × (donor − current). Delta adds amount × (donor − reference). For a tied base and serialized donor head use `head_policy: untie` above operations and select `component: lm_head` with `operation: replace`. This creates a separate head and updates both configuration levels. Retest model loading afterward.

The adjacent surgery JSON compares raw tensor hashes. Verification rereads output tensors and records serialized shard hashes. A shard hash can change because of ordering or header changes alone. Only standard tokenizer/configuration sidecar formats are copied. Review custom processors before using the output.

## A/B testing

```bash
mergekit-compare ./model-a ./modified --suite examples/workbench/roleplay.yml --output ./comparison
python examples/workbench/recall.py > recall.json
mergekit-compare ./model-a ./modified --suite recall.json --output ./recall-results
```

The server runs one checkpoint at a time. Each prompt uses the same initial seed across models, incremented per repeat. A seed does not guarantee deterministic GPU kernels. Results include JSON, JSONL, CSV and offline HTML. Enter subjective ratings manually in the CSV. The speed metric divides reported completion tokens by total request duration. First-content time excludes empty stream events. Repeated trigram fraction uses lowercased whitespace-separated words. No remote judge is invoked.
