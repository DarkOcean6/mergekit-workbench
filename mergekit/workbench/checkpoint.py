"""Read only safetensors headers. Offsets are absolute within their shard."""
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

WIDTH = {k: n for n, keys in [(1,"BOOL U8 I8 F8_E4M3 F8_E5M2 F8_E8M0"),
         (2,"I16 U16 BF16 F16"), (4,"I32 U32 F32"), (8,"F64 I64 U64 C64")] for k in keys.split()}
LAYER = re.compile(r"(?:^|\.)(?:language_model\.|model\.)?layers\.(\d+)\.")


def language(name):
    return "language_model." in name or name.startswith(("lm_head.", "model.layers.", "model.embed_tokens.", "model.norm."))


def vocabulary(name):
    return language(name) and name.endswith(("embed_tokens.weight","embed_tokens_per_layer.weight","lm_head.weight"))


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Tensor:
    file: Path
    offset: int
    size: int
    dtype: str
    shape: tuple

    def chunks(self):
        with self.file.open("rb") as f:
            f.seek(self.offset)
            left = self.size
            while left:
                block = f.read(min(left, 4 << 20))
                if not block:
                    raise ValueError(f"Truncated {self.file}")
                yield block
                left -= len(block)


def read_shard(path):
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if not 2 <= length <= 100_000_000:
            raise ValueError("Invalid header size")
        header = json.loads(f.read(length), object_pairs_hook=unique)
    header.pop("__metadata__", None)
    end = 0
    for name, meta in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        start, stop = meta["data_offsets"]
        shape = tuple(meta["shape"])
        dtype = meta["dtype"]
        if any(type(x) is not int or x < 0 for x in shape) or start != end or stop-start != math.prod(shape)*WIDTH[dtype]:
            raise ValueError(f"Invalid layout for {name}")
        yield name, Tensor(path, length+8+start, stop-start, dtype, shape)
        end = stop
    if path.stat().st_size != length+8+end:
        raise ValueError(f"Incorrect shard size: {path}")


class Checkpoint:
    def __init__(self, folder):
        self.path = Path(folder).resolve()
        self.cfg = json.loads((self.path/"config.json").read_text(), object_pairs_hook=unique)
        self.text = self.cfg.get("text_config") or self.cfg
        self.gemma = str(self.cfg.get("model_type", "")).startswith("gemma4")
        index = self.path/"model.safetensors.index.json"
        mapping = json.loads(index.read_text(), object_pairs_hook=unique)["weight_map"] if index.exists() else None
        self.tensors = {}
        for shard in sorted(set(mapping.values()) if mapping is not None else ["model.safetensors"]):
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError("Invalid shard path")
            for name, item in read_shard(self.path/shard):
                if name in self.tensors or (mapping is not None and mapping.get(name) != shard):
                    raise ValueError(f"Duplicate or misindexed tensor: {name}")
                self.tensors[name] = item
        if not self.tensors or (mapping is not None and self.tensors.keys() != mapping.keys()):
            raise ValueError("Empty or incomplete model index")
        self.size = sum(t.size for t in self.tensors.values())
        self.tied = self.text.get("tie_word_embeddings", self.cfg.get("tie_word_embeddings"))
        self.head = next((n for n in self.tensors if n.endswith("lm_head.weight")), None)
        self.embed = next((n for n in self.tensors if language(n) and n.endswith("embed_tokens.weight")), None)
        if self.gemma:
            self.check_gemma()

    def check_gemma(self):
        if self.tied is None:
            # Gemma4TextConfig defaults to tied when omitted from serialized config.
            self.tied = True
        if self.cfg.get("tie_word_embeddings", self.tied) != self.tied:
            raise ValueError("Conflicting root and text tie_word_embeddings")
        if not self.embed or bool(self.head) == self.tied:
            raise ValueError("Gemma embedding/head inventory conflicts with tie_word_embeddings")
        for name in filter(None, (self.head, self.embed)):
            if self.tensors[name].shape != (self.text["vocab_size"], self.text["hidden_size"]):
                raise ValueError(f"Vocabulary/hidden size mismatch for {name}")
        layers = {int(m[1]) for n in self.tensors if language(n) and (m := LAYER.search(n))}
        if layers != set(range(self.text["num_hidden_layers"])):
            raise ValueError("Incomplete Gemma layer inventory")
        tokenizer = self.path/"tokenizer.json"
        if tokenizer.exists():
            tok = json.loads(tokenizer.read_text())
            vocab = tok.get("model", {}).get("vocab", {})
            ids = list(vocab.values()) if isinstance(vocab, dict) else list(range(len(vocab)))
            ids.extend(t["id"] for t in tok.get("added_tokens", []))
            if ids and max(ids) >= self.text["vocab_size"]:
                raise ValueError("Tokenizer ID exceeds embedding rows")

    def compatible(self, other, align=False):
        for key in ("model_type","architectures"):
            if self.cfg.get(key) != other.cfg.get(key):
                raise ValueError(f"Incompatible {key}")
        for key in ("hidden_size","num_hidden_layers","num_experts","num_attention_heads",
                    "num_key_value_heads","layer_types","head_dim","num_kv_shared_layers"):
            if self.text.get(key) != other.text.get(key):
                raise ValueError(f"Incompatible text configuration: {key}")
        if self.tied != other.tied:
            raise ValueError("Mixed tied/untied models. Explicitly transplant and untie first.")
        if self.tensors.keys() != other.tensors.keys():
            raise ValueError(f"Different tensor sets: {sorted(self.tensors.keys() ^ other.tensors.keys())[:5]}")
        for name, t in self.tensors.items():
            shape = other.tensors[name].shape
            if shape != t.shape and not (align and vocabulary(name) and shape[1:] == t.shape[1:]):
                raise ValueError(f"Shape mismatch: {name}")
