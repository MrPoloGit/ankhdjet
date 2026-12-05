"""HGRN-bit (MatMul-free LM, ridger/matmulfreellm) config parsing:
pure synthetic-config unit tests for the generic architecture support
in ankhdjet/frontend/hf.py (HGRNBitArch, parse_hgrn_bit_config,
hgrn_bit_block_projections, build_hgrn_bit_ir). Config.json fields
were read directly from a real checkpoint (ridger/MMfreeLM-370M), not
assumed from the paper or training code -- see HGRNBitArch's own
docstring for that investigation.

Real-checkpoint tests (config/weight decode against
ridger/MMfreeLM-370M and -1.3B) live in the sibling `matmulfree-tapeout`
project now, not here -- same split ankhdjet's binary-support work
made for FBI-LLM: generic capability stays in ankhdjet, checkpoint-
specific validation moves to the project that tracks that checkpoint.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ankhdjet.frontend.hf import (
    HGRNBitArch, build_hgrn_bit_ir, hgrn_bit_block_projections,
    parse_hgrn_bit_config,
)
from ankhdjet.frontend.ir import LayerType

pytestmark = pytest.mark.package


def _synthetic_config(**overrides) -> dict:
    cfg = {
        "model_type": "hgrn_bit",
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_heads": 1,
        "expand_ratio": 1,
        "hidden_ratio": 4,
        "intermediate_size": None,
        "vocab_size": 32000,
        "max_position_embeddings": 2048,
    }
    cfg.update(overrides)
    return cfg


def test_intermediate_size_resolved_from_hidden_ratio():
    """intermediate_size: null is the normal case; it must resolve to
    int(hidden_size * hidden_ratio * 2/3) truncated, then rounded UP to
    the next multiple of 256 -- NOT round-to-nearest, which an earlier
    version of this function used and which silently gives the wrong
    answer for MMfreeLM-1.3B (5376, round-to-nearest) vs the real
    checkpoint's actual down_proj shape (5632, ceiling) -- the two
    formulas agree for 370M and 2.7B, which is exactly why checking
    only one size would not have caught this."""
    arch = parse_hgrn_bit_config(_synthetic_config())
    assert arch.intermediate_size == 2816   # 370M: round and ceiling agree
    arch_1_3b = parse_hgrn_bit_config(_synthetic_config(hidden_size=2048))
    assert arch_1_3b.intermediate_size == 5632   # 1.3B: they do NOT agree
    # an explicit config value is trusted, not recomputed
    arch2 = parse_hgrn_bit_config(_synthetic_config(intermediate_size=999))
    assert arch2.intermediate_size == 999


def test_recurrent_state_values_is_one_vector_per_block():
    """The recurrent state is one (num_heads, head_dim) vector per
    block -- input_dim scalars, not a matrix -- confirmed against
    `init_state` in the training repo's hgrn_bit.py. The one real new
    area cost this architecture needs beyond ternary fabric weights
    (an SRAM/register analog of the KV cache); the elementwise gating
    compute is deliberately uncosted, matching how this estimator
    already treats BitNet's own activations/norms."""
    arch = parse_hgrn_bit_config(_synthetic_config(num_hidden_layers=24, expand_ratio=2))
    assert arch.recurrent_state_values == 24 * arch.input_dim == 24 * 2048


def test_rejects_non_hgrn_bit_config():
    with pytest.raises(ValueError, match="hgrn_bit"):
        parse_hgrn_bit_config({"model_type": "llama"})


def test_block_projections_shape_and_naming():
    """6 BitLinear projections per block: f/i/g/o in the recurrent mixer
    (no q/k/v, no KV cache), gate_proj (output doubled for the
    swiglu split) and down_proj in the MLP (no up_proj)."""
    arch = parse_hgrn_bit_config(_synthetic_config(expand_ratio=2))
    rows = hgrn_bit_block_projections(arch, 3)
    names = [r[0] for r in rows]
    assert names == ["b3_f", "b3_i", "b3_g", "b3_o", "b3_gate", "b3_down"]
    dims = {r[0]: (r[2], r[3]) for r in rows}
    d = arch.hidden_size * arch.expand_ratio   # input_dim, expand_ratio=2 here
    assert dims["b3_f"] == (arch.hidden_size, d)
    assert dims["b3_i"] == (arch.hidden_size, d)
    assert dims["b3_g"] == (arch.hidden_size, d)
    assert dims["b3_o"] == (d, arch.hidden_size)
    assert dims["b3_gate"] == (arch.hidden_size, 2 * arch.intermediate_size)
    assert dims["b3_down"] == (arch.intermediate_size, arch.hidden_size)
    paths = {r[0]: r[1] for r in rows}
    assert paths["b3_f"] == "model.layers.3.attn.f_proj"
    assert paths["b3_gate"] == "model.layers.3.mlp.gate_proj"


def test_build_ir_has_embed_as_embedding_type():
    """Unlike the llama family (embed_tokens is never loaded into the
    IR -- every known release keeps it tied/off-fabric), HGRN-bit's
    embeddings are themselves ternary, so they get a real IR layer,
    tagged EMBEDDING not LINEAR."""
    arch = parse_hgrn_bit_config(_synthetic_config(num_hidden_layers=2))
    model = build_hgrn_bit_ir(arch)
    by_name = {L.name: L for L in model.layers}
    assert by_name["embed"].layer_type == LayerType.EMBEDDING
    assert by_name["embed"].input_dim == arch.vocab_size
    assert by_name["embed"].output_dim == arch.hidden_size
    assert by_name["b0_f"].layer_type == LayerType.LINEAR
    assert len(model.layers) == 1 + 2 * 6 + 1   # embed + 2 blocks + lm_head
