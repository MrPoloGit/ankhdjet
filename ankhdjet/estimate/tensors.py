"""Arrays for the area model from a checkpoint's safetensors headers, read
without downloading a weight.

A group file maps tensor names to how their arrays are built. Rules match the
full tensor name top to bottom and the first match wins. A tensor no rule
matches stays off the fabric.

    - match: "\\.mlp\\."          # a regular expression
      bits: 6                    # stored bits per weight
      cols_per_lane: 8           # columns per lane, omit for one lane per output
    - match: "embed_tokens"
      bits: 8
      lanes: false               # a lookup table, read with no lanes
      requantize: false          # no requantizers of its own
    - match: "packed$"
      bits: 4
      packing: 2                 # weights stored per tensor element
    - match: "scale$"
      off_fabric: true           # counted in another group's bits
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from ankhdjet.estimate.area_model import ArrayPlan, Precision
from ankhdjet.frontend.ir import Layer, LayerType, ModelIR, QuantScheme, WeightTensor

DEFAULT_PRECISION = "multibit"
# Tensors whose outputs a token leaves in the KV cache, a byte per element: the
# compressed key-value projection of latent attention and the sparse-attention
# indexer's key. Layers without them keep no cache of this shape.
KV_CACHE_TENSORS = re.compile(r"kv_a_proj|indexer\.wk")


@dataclass(frozen=True)
class GroupRule:
    pattern: re.Pattern
    plan: ArrayPlan | None          # None = off the fabric
    packing: int = 1                # weights stored per tensor element


def load_rules(path: str | Path, precisions: dict[str, Precision]) -> list[GroupRule]:
    rules = []
    for entry in yaml.safe_load(Path(path).read_text()):
        entry = dict(entry)
        pattern = re.compile(entry.pop("match"))
        if entry.pop("off_fabric", False):
            rules.append(GroupRule(pattern, None))
            continue
        packing = entry.pop("packing", 1)
        precision = precisions[entry.pop("precision", DEFAULT_PRECISION)]
        rules.append(GroupRule(pattern, ArrayPlan(precision, **entry), packing))
    return rules


def tensor_shapes(repo_id: str) -> dict[str, tuple[int, ...]]:
    from huggingface_hub import get_safetensors_metadata
    meta = get_safetensors_metadata(repo_id)
    return {name: tuple(info.shape)
            for shard in meta.files_metadata.values()
            for name, info in shard.tensors.items()}


def model_from_tensors(
    name: str, shapes: dict[str, tuple[int, ...]], rules: list[GroupRule],
) -> tuple[ModelIR, dict[str, ArrayPlan], list[str]]:
    """The area model's view of a checkpoint: its arrays, the plan of each, and
    the tensors left off the fabric. A weight tensor is (outputs, inputs)."""
    weight = WeightTensor(name="weight", data=np.zeros((1, 1)), scheme=QuantScheme.FLOAT)
    layers, plans, off_fabric = [], {}, []
    for tensor, shape in shapes.items():
        rule = next((r for r in rules if r.pattern.search(tensor)), None)
        if rule is None or rule.plan is None:
            off_fabric.append(tensor)
            continue
        layers.append(Layer(name=tensor, layer_type=LayerType.LINEAR, weights={"weight": weight},
                            input_dim=math.prod(shape[1:]) * rule.packing, output_dim=shape[0]))
        plans[tensor] = rule.plan
    return ModelIR(name=name, layers=layers), plans, off_fabric


def cached_bytes_per_token(model: ModelIR) -> int:
    """Bytes a token adds to the KV cache when the fabric's tensors show it, else 0."""
    return sum(l.output_dim for l in model.layers if KV_CACHE_TENSORS.search(l.name))
