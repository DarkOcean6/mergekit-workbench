"""Plan the exact serialized layout, including layers with nonuniform keys."""
import logging
from mergekit.workbench.checkpoint import Checkpoint, LAYER, language, vocabulary


def architecture(config, options):
    from mergekit.architecture.base import ModelArchitecture, ModuleDefinition, WeightInfo
    from mergekit.architecture.json_definitions import JsonModuleArchitecture, JsonModuleArchDef, JsonLayerTemplates
    if not config.models:
        raise ValueError("Gemma 4 requires complete models, not resliced layers")
    refs = list(config.referenced_models())
    ref = config.base_model or refs[0]
    base = Checkpoint(ref.local_path(options.transformers_cache))
    for model in refs:
        if model != ref:
            base.compatible(Checkpoint(model.local_path(options.transformers_cache)),
                            bool(config.tokenizer or config.tokenizer_source))
    if base.text.get("num_experts") or any(".experts." in k for k in base.tensors):
        logging.warning("MoE assumes identical expert ordering. Use elementwise methods for packed experts.")
    if (config.tokenizer or config.tokenizer_source) and any(k.endswith("embed_tokens_per_layer.weight") for k in base.tensors):
        raise ValueError("Token remapping for per-layer embeddings requires independent validation. Use matching tokenizers without remapping.")
    layers = [[] for _ in range(base.text["num_hidden_layers"])]
    pre, post = [], []
    for name in sorted(base.tensors):
        weight = WeightInfo(name=name, vocabulary_axis=0 if vocabulary(name) else None)
        match = LAYER.search(name)
        if match and language(name):
            layers[int(match[1])].append(weight)
        elif name == base.head:
            post.append(weight)
        else:
            pre.append(weight)

    class Inventory(JsonModuleArchitecture):
        rows: tuple

        def layer_weights(self, index, config):
            return list(self.rows[index])

    prefix = "text_config." if "text_config" in base.cfg else ""
    kind = base.cfg["model_type"]
    names = base.cfg.get("architectures") or []
    module = Inventory(rows=tuple(tuple(x) for x in layers), definition=JsonModuleArchDef(
        model_type=kind, architectures=names, pre_weights=pre, post_weights=post,
        layer_templates=JsonLayerTemplates(weights=[]), override_num_layers=len(layers)))
    return ModelArchitecture(modules={"default":ModuleDefinition(architecture=module)},
        architectures=names, model_type=kind, vocab_size_config_key=prefix+"vocab_size",
        tagalong_files=[f for f in ("preprocessor_config.json","processor_config.json","video_preprocessor_config.json")
                        if (base.path/f).exists()])
