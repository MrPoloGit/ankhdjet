"""HuggingFace ternary-checkpoint loader.

Ingests any HuggingFace transformer checkpoint whose matmul weights are
ternary; BitNet b1.58 is the headline family, not a requirement. Two
entry points:
    load_config(repo_id)  -> ModelIR built from the published architecture
                             (config.json only, ~2 KB download)
    load_weights(repo_id) -> ModelIR with real ternary weights decoded
                             from the safetensors payload

The config-only path is enough for area + throughput reports, since the
area model reads only layer.input_dim / layer.output_dim. The full weight
path is needed for emission and bit-exact validation.

Weight storage formats, detected per tensor:
  - packed uint8 (the transformers bitnet convention): four ternary
    values per byte, lane i at bits [2i, 2i+1], encoded {0,1,2} - 1,
    with the per-tensor scale in a sibling ".weight_scale" tensor
  - ternary-valued float (bf16/fp16/fp32 storing exactly {-s, 0, +s},
    the unpacked convention of TriLM-class releases): sign() recovers
    the weights and s is the embedded scale
  - group-scaled ternary float (every run of G input positions of a row
    holds {-s_g, 0, +s_g} with its own s_g; the unpacked convention of the
    Bonsai-class releases, G = 128): sign() recovers the weights and the
    per-group scales stay on the tensor as an (input groups x outputs)
    array, since a per-tensor scale cannot carry them
  - anything else is refused as non-ternary; for checkpoints that store
    QAT master weights (quantized at inference time), pass
    quantize="absmean" to apply the b1.58 transform
    (scale = mean|W|, W = clip(round(W/scale), -1, 1)) at load

The matmul-resident layers captured per transformer block use the
llama-family module naming shared by the known ternary releases
(BitNet, TriLM, Falcon-E, ternarized Llama):
  q_proj, k_proj, v_proj, o_proj                 (attention projections)
  gate_proj, up_proj, down_proj                  (SwiGLU/ReLU^2 MLP)
Plus a final lm_head (vocab projection). Attention compute itself
(softmax(QK^T/sqrt(d))V) is NOT a LINEAR layer and is handled separately
by a fixed-function ATTENTION_BLOCK in the area model.

Hybrid-attention configs name each block's type in `layer_types`; a linear-attention
block (gated delta rule) carries its projections under linear_attn:
  in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj
and keeps a fixed recurrent state per stream instead of a KV cache. A
multimodal wrapper nests the language model's config under `text_config`
and its tensors under model.language_model; the vision tower is not
ternary and is not part of the IR.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ankhdjet.frontend.ir import (
    Layer, LayerType, ModelIR, QuantScheme, WeightTensor,
)


@dataclass
class TransformerArch:
    """Subset of llama-family config.json fields used to build the IR,
    with the hybrid-attention fields: the per-block layer types, the linear-attention head geometry, and the
    output gate that doubles q_proj."""
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int
    name: str = "model"
    layer_types: tuple = ()          # per block: "full_attention" or "linear_attention"; empty = all full
    linear_num_key_heads: int = 0
    linear_key_head_dim: int = 0
    linear_num_value_heads: int = 0
    linear_value_head_dim: int = 0
    attn_output_gate: bool = False   # q_proj also emits a per-head gate: twice the columns
    hf_prefix: str = "model"         # module path of the language model in the safetensors

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def qkv_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def q_out_dim(self) -> int:
        return self.qkv_dim * (2 if self.attn_output_gate else 1)

    def layer_type(self, b: int) -> str:
        return self.layer_types[b] if self.layer_types else "full_attention"

    @property
    def n_full_attention_layers(self) -> int:
        """blocks with a KV cache"""
        return sum(1 for b in range(self.num_hidden_layers) if self.layer_type(b) == "full_attention")

    @property
    def n_linear_attention_layers(self) -> int:
        return self.num_hidden_layers - self.n_full_attention_layers

    @property
    def linear_state_values(self) -> int:
        """the recurrent state a stream keeps across the linear-attention
        blocks: one key-dim x value-dim matrix per value head per block,
        plus the short convolution window over the qkv projection"""
        per_block = (self.linear_num_value_heads * self.linear_key_head_dim * self.linear_value_head_dim
                     + 4 * (2 * self.linear_num_key_heads * self.linear_key_head_dim
                            + self.linear_num_value_heads * self.linear_value_head_dim))
        return self.n_linear_attention_layers * per_block


@dataclass
class HGRNBitArch:
    """HGRN-bit (MatMul-free LM, ridger/matmulfreellm) config, config.json
    `model_type: "hgrn_bit"`. Wholly different shape from the llama/Qwen
    family TransformerArch models: no attention heads or KV cache -- a
    linear-RNN mixer (f/i/g/o BitLinear projections implementing an HGRN
    gating recursion) replaces self_attn entirely, and the MLP has only
    gate_proj (doubled output, split into a swiglu gate+value pair) and
    down_proj, no up_proj. Confirmed against a real checkpoint
    (ridger/MMfreeLM-370M): every BitLinear weight -- including
    embeddings and lm_head, neither kept full-precision here unlike
    BitNet -- is a continuous QAT master weight recovered by the
    existing absmean ladder (`load_weights(..., quantize="absmean")`);
    this is not a new quantization scheme, only a new architecture.
    """
    hidden_size: int
    num_hidden_layers: int
    num_heads: int
    expand_ratio: int
    intermediate_size: int   # resolved from hidden_ratio when config.json carries null
    vocab_size: int
    max_position_embeddings: int
    name: str = "model"
    hf_prefix: str = "model"

    @property
    def input_dim(self) -> int:
        """The recurrent mixer's working width (i/f/g_proj output, o_proj
        input): hidden_size * expand_ratio."""
        return self.hidden_size * self.expand_ratio

    @property
    def recurrent_state_values(self) -> int:
        """The recurrent state every stream keeps across all blocks: one
        scalar per (head, head_dim) pair per block -- confirmed against
        `mmfreelm/layers/hgrn_bit.py`'s `init_state`
        (`param.new_zeros(batch_size, num_heads, head_dim)`), i.e. one
        vector of size input_dim per block, not a matrix the way
        gated-delta-net's linear-attention state is (see
        TransformerArch.linear_state_values for that shape) -- HGRN's
        recursion (`state_t = f_t * state_{t-1} + i_t`) is purely
        elementwise, no outer product. This is the one genuinely new
        area cost this architecture needs beyond the ternary fabric
        weights (an SRAM/register analog of the KV cache); the
        elementwise gating compute itself (sigmoid, swiglu, the gated
        RMSNorm) is deliberately NOT costed here, the same way BitNet's
        own swish activation and attn_norm/mlp_norm RMSNorms are not
        costed anywhere in this estimator today -- adding a costing
        model for this architecture's elementwise ops that no other
        architecture has would be new, uncalibrated precision, not
        parity. Short-conv state (`use_short_conv`) is excluded: false
        in all three released checkpoint sizes checked (370M/1.3B/2.7B).
        """
        return self.num_hidden_layers * self.input_dim


def _fetch_config(repo_id: str) -> dict:
    """Download just config.json from HuggingFace (~2 KB)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=repo_id, filename="config.json")
    return json.loads(Path(path).read_text())


def parse_hf_config(cfg: dict, name: str = "model") -> TransformerArch:
    prefix = "model"
    if isinstance(cfg.get("text_config"), dict):
        cfg = cfg["text_config"]
        prefix = "model.language_model"
    head_dim = cfg.get("head_dim")
    if head_dim is None:
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    n_layers = cfg["num_hidden_layers"]
    layer_types = tuple(cfg.get("layer_types") or ())
    if not layer_types and cfg.get("full_attention_interval"):
        k = int(cfg["full_attention_interval"])
        layer_types = tuple("full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(n_layers))
    if layer_types and len(layer_types) != n_layers:
        raise ValueError(f"{name}: layer_types names {len(layer_types)} blocks, config has {n_layers}")
    unknown = sorted(set(layer_types) - {"full_attention", "linear_attention"})
    if unknown:
        raise ValueError(f"{name}: block types {unknown} have no projection map in the frontend")
    linear = {k: int(cfg.get(k, 0)) for k in ("linear_num_key_heads", "linear_key_head_dim",
                                                "linear_num_value_heads", "linear_value_head_dim")}
    if "linear_attention" in layer_types and not all(linear.values()):
        raise ValueError(f"{name}: linear-attention blocks without their head geometry in the config")
    return TransformerArch(
        hidden_size=cfg["hidden_size"],
        num_hidden_layers=n_layers,
        num_attention_heads=cfg["num_attention_heads"],
        head_dim=head_dim,
        num_key_value_heads=cfg.get("num_key_value_heads", cfg["num_attention_heads"]),
        intermediate_size=cfg["intermediate_size"],
        vocab_size=cfg["vocab_size"],
        max_position_embeddings=cfg.get("max_position_embeddings", 4096),
        name=name,
        layer_types=layer_types,
        attn_output_gate=bool(cfg.get("attn_output_gate", False)),
        hf_prefix=prefix,
        **linear,
    )


def block_projections(arch: TransformerArch, b: int) -> list[tuple[str, str, int, int]]:
    """The matmul-resident projections of block `b`: (IR layer name, the
    module path in the checkpoint, input_dim, output_dim). A full-attention
    block has q, k, v, o; a linear-attention block has the joined q/k/v
    projection, the gate z, the decay a and b, and the output projection;
    both have the gated MLP."""
    h, ff = arch.hidden_size, arch.intermediate_size
    base = f"{arch.hf_prefix}.layers.{b}"
    if arch.layer_type(b) == "linear_attention":
        kd = arch.linear_num_key_heads * arch.linear_key_head_dim
        vd = arch.linear_num_value_heads * arch.linear_value_head_dim
        rows = [
            (f"b{b}_qkv", f"{base}.linear_attn.in_proj_qkv", h, 2 * kd + vd),
            (f"b{b}_z",   f"{base}.linear_attn.in_proj_z", h, vd),
            (f"b{b}_a",   f"{base}.linear_attn.in_proj_a", h, arch.linear_num_value_heads),
            (f"b{b}_b",   f"{base}.linear_attn.in_proj_b", h, arch.linear_num_value_heads),
            (f"b{b}_o",   f"{base}.linear_attn.out_proj", vd, h),
        ]
    else:
        rows = [
            (f"b{b}_q", f"{base}.self_attn.q_proj", h, arch.q_out_dim),
            (f"b{b}_k", f"{base}.self_attn.k_proj", h, arch.kv_dim),      # GQA: K only num_key_value_heads * head_dim
            (f"b{b}_v", f"{base}.self_attn.v_proj", h, arch.kv_dim),
            (f"b{b}_o", f"{base}.self_attn.o_proj", arch.qkv_dim, h),
        ]
    rows += [
        (f"b{b}_gate", f"{base}.mlp.gate_proj", h, ff),
        (f"b{b}_up",   f"{base}.mlp.up_proj", h, ff),
        (f"b{b}_down", f"{base}.mlp.down_proj", ff, h),
    ]
    return rows


def _zero_weight() -> WeightTensor:
    """Placeholder weight for area-only IR construction. The area model
    reads layer.input_dim / layer.output_dim only - never the data array -
    so a 1x1 dummy keeps memory bounded for multi-billion-parameter shapes."""
    return WeightTensor(name="weight", data=np.zeros((1, 1), dtype=np.int64),
                        scheme=QuantScheme.TERNARY)


def _warn_placeholder(layer_name: str, why: str) -> None:
    """Loudly flag a layer whose real weights could not be loaded: its
    dimensions stay correct (area/throughput reports are unaffected) but
    its data array is a 1x1 placeholder, so any weight-dependent consumer
    (emission, bit-exact validation) must not use this layer."""
    import warnings
    warnings.warn(
        f"{layer_name}: weights unavailable ({why}); keeping 1x1 placeholder "
        f"with scale=1.0 - dims are real, weight DATA is not",
        stacklevel=3,
    )


def build_ir_from_arch(arch: TransformerArch) -> ModelIR:
    """Construct a ModelIR with the matmul-resident LINEAR layers of every
    block (see block_projections) plus a final lm_head. Attention compute
    is handled separately."""
    layers: list[Layer] = []

    def add(lname: str, n: int, m: int) -> None:
        layers.append(Layer(
            name=lname, layer_type=LayerType.LINEAR,
            weights={"weight": _zero_weight()},
            input_dim=n, output_dim=m,
        ))

    for b in range(arch.num_hidden_layers):
        for lname, _, n, m in block_projections(arch, b):
            add(lname, n, m)
    add("lm_head", arch.hidden_size, arch.vocab_size)

    return ModelIR(name=arch.name, layers=layers)


def parse_hgrn_bit_config(cfg: dict, name: str = "model") -> HGRNBitArch:
    """Parse an HGRN-bit (`model_type: "hgrn_bit"`) config.json. Fields
    are named nothing like the llama family's (no num_attention_heads,
    no intermediate_size unless explicitly set) -- confirmed against
    ridger/MMfreeLM-370M's real config.json, not assumed from the
    paper. `intermediate_size: null` is the normal case; it is resolved
    the exact way HGRNBitMLP.__init__ does it (quoting
    modeling_hgrn_bit.py verbatim): `intermediate_size =
    int(hidden_size * hidden_ratio * 2 / 3); intermediate_size = 256 *
    ((intermediate_size + 256 - 1) // 256)` -- truncate first, then
    round UP to the next multiple of 256, not round-to-nearest. The
    two agree for 370M and 2.7B (2816, 6912) but NOT for 1.3B, where
    round-to-nearest silently gives 5376 against the real 5632 -- a
    bug an earlier version of this function had, caught only by
    reading the source directly rather than trusting that the 370M
    match generalized."""
    if cfg.get("model_type") != "hgrn_bit":
        raise ValueError(f"{name}: not an hgrn_bit config (model_type={cfg.get('model_type')!r})")
    hidden_size = cfg["hidden_size"]
    hidden_ratio = cfg.get("hidden_ratio", 4)
    intermediate = cfg.get("intermediate_size")
    if not intermediate:
        raw = int(hidden_size * hidden_ratio * 2 / 3)
        intermediate = 256 * ((raw + 256 - 1) // 256)
    return HGRNBitArch(
        hidden_size=hidden_size,
        num_hidden_layers=cfg["num_hidden_layers"],
        num_heads=cfg.get("num_heads", 1),
        expand_ratio=cfg.get("expand_ratio", 1),
        intermediate_size=intermediate,
        vocab_size=cfg["vocab_size"],
        max_position_embeddings=cfg.get("max_position_embeddings", 2048),
        name=name,
        hf_prefix="model",
    )


def hgrn_bit_block_projections(arch: HGRNBitArch, b: int) -> list[tuple[str, str, int, int]]:
    """The 6 matmul-resident BitLinear projections of HGRN-bit block `b`:
    (IR layer name, module path, input_dim, output_dim). No q/k/v/o,
    no up_proj -- the recurrent mixer (f/i/g_proj -> HGRN gating
    recursion -> gated norm -> o_proj) replaces self-attention, and
    the MLP's gate_proj alone carries both the gate and value halves
    (output width 2x intermediate_size, split+swiglu'd before
    down_proj) -- confirmed against real tensor shapes, not assumed.
    Each BitLinear's own input RMSNorm (`<proj>.norm.weight`) and the
    block-level attn_norm/mlp_norm/g_norm are intentionally not
    modeled in the IR: no existing architecture in this frontend loads
    norm weights into the IR (BitNet's attn_norm/mlp_norm are equally
    skipped), only matmul-resident ternary weights are."""
    h, d, ff = arch.hidden_size, arch.input_dim, arch.intermediate_size
    base = f"{arch.hf_prefix}.layers.{b}"
    return [
        (f"b{b}_f", f"{base}.attn.f_proj", h, d),
        (f"b{b}_i", f"{base}.attn.i_proj", h, d),
        (f"b{b}_g", f"{base}.attn.g_proj", h, d),
        (f"b{b}_o", f"{base}.attn.o_proj", d, h),
        (f"b{b}_gate", f"{base}.mlp.gate_proj", h, 2 * ff),
        (f"b{b}_down", f"{base}.mlp.down_proj", ff, h),
    ]


def build_hgrn_bit_ir(arch: HGRNBitArch) -> ModelIR:
    """Construct a ModelIR with every block's 6 BitLinear projections
    plus embeddings and lm_head. Unlike the llama-family path (whose
    embed_tokens is tied/off-fabric for every known release),
    HGRN-bit's embeddings ARE ternary (confirmed against the real
    checkpoint), so they get a real EMBEDDING-type IR layer here -- the
    one new layer kind this architecture actually uses. The recurrent
    mixer's own gating recursion (sigmoid/swiglu/HGRN state update) and
    the MLP's swiglu split have no matmul and are not represented here,
    the same "behavioral, not a LINEAR layer" treatment attention
    compute gets for the llama family.
    """
    layers: list[Layer] = []

    def add(lname: str, n: int, m: int, layer_type: LayerType = LayerType.LINEAR) -> None:
        layers.append(Layer(
            name=lname, layer_type=layer_type,
            weights={"weight": _zero_weight()},
            input_dim=n, output_dim=m,
        ))

    add("embed", arch.vocab_size, arch.hidden_size, LayerType.EMBEDDING)
    for b in range(arch.num_hidden_layers):
        for lname, _, n, m in hgrn_bit_block_projections(arch, b):
            add(lname, n, m)
    add("lm_head", arch.hidden_size, arch.vocab_size)

    return ModelIR(name=arch.name, layers=layers)


def load_config(repo_id: str = "microsoft/bitnet-b1.58-2B-4T"
               ) -> tuple[ModelIR, TransformerArch | HGRNBitArch]:
    """Architecture-only IR from a HuggingFace config.json.

    No full safetensors download, no torch dependency. Sufficient for
    area + throughput reports. Use load_weights() for bit-exact validation.
    Dispatches on `model_type`: "hgrn_bit" (MatMul-free LM) builds an
    HGRNBitArch/IR; everything else goes through the llama-family path.
    """
    cfg = _fetch_config(repo_id)
    name = repo_id.split("/")[-1].replace("-", "_")
    if cfg.get("model_type") == "hgrn_bit":
        arch = parse_hgrn_bit_config(cfg, name=name)
        return build_hgrn_bit_ir(arch), arch
    arch = parse_hf_config(cfg, name=name)
    return build_ir_from_arch(arch), arch


def unpack_ternary_uint8(packed: np.ndarray) -> np.ndarray:
    """Unpack 4 ternary values from each uint8 byte (HF convention).

    Per transformers/integrations/bitnet.py: lane i fills a CONTIGUOUS block
    [i*N : (i+1)*N] of the output, NOT interleaved at element granularity.
    For a 1-D packed array of length N, the unpacked length is 4*N with
        out[i*N : (i+1)*N] = ((packed >> (2*i)) & 0x3) - 1

    For a 2-D packed tensor of shape (n_packed_rows, m), the unpacking
    happens along axis 0; output shape is (4*n_packed_rows, m).
    """
    p = np.asarray(packed, dtype=np.uint8)
    n = p.shape[0]
    out_shape = (n * 4,) + p.shape[1:]
    out = np.empty(out_shape, dtype=np.int8)
    for lane in range(4):
        out[lane * n : (lane + 1) * n] = ((p >> (2 * lane)) & 0x3).astype(np.int8) - 1
    return out


def decode_ternary(raw: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Decode one stored weight tensor into (ternary int8 array, embedded
    scale), or None if the storage is not exactly ternary.

    uint8 input is treated as the packed 2-bit format (embedded scale 1.0;
    the per-tensor scale lives in a sibling tensor). Float input decodes
    when its distinct values are a subset of {-s, 0, +s} for a single
    s > 0: the weights are sign() and s is the embedded scale. Asymmetric
    or more-than-three-valued tensors return None.
    """
    if raw.dtype == np.uint8:
        return unpack_ternary_uint8(raw), 1.0
    vals = np.unique(raw)
    if vals.size > 3:
        return None
    pos = [float(v) for v in vals if v > 0]
    neg = [float(-v) for v in vals if v < 0]
    if len(pos) > 1 or len(neg) > 1:
        return None
    scales = set(pos) | set(neg)
    if not scales:  # all-zero tensor
        return np.zeros(raw.shape, dtype=np.int8), 1.0
    if len(scales) > 1:  # {-a, 0, +b} with a != b is not a scaled ternary
        return None
    return np.sign(raw).astype(np.int8), scales.pop()


GROUP_SIZES = (256, 128, 64, 32)     # candidate group lengths, largest first


def decode_group_ternary(raw: np.ndarray, groups: tuple = GROUP_SIZES
                         ) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Decode a (out_features, in_features) float tensor stored as
    group-scaled ternary into (ternary int8 array, scales (out, in/G) float32,
    G), or None. A group is consistent when every nonzero of each run of G
    input positions has one magnitude; the largest consistent candidate is
    the checkpoint's group (a run consistent at G is also consistent at every
    divisor of G). An all-zero group has scale 0."""
    if raw.dtype == np.uint8 or raw.ndim != 2:
        return None
    x = np.asarray(raw, dtype=np.float32)
    n_out, n_in = x.shape
    mag = np.abs(x)
    for g in groups:
        if n_in % g:
            continue
        blk = mag.reshape(n_out, n_in // g, g)
        s = blk.max(axis=2)
        if np.all((blk == s[:, :, None]) | (blk == 0)):
            return np.sign(x).astype(np.int8), s.astype(np.float32), g
    return None


def is_group_ternary(raw: np.ndarray, group: int = 128,
                     sample_rows: int = 8) -> bool:
    """Sampled test for group-scaled ternary storage: every length-`group`
    column segment of the sampled rows holds values in {-s, 0, +s} for a
    per-segment s. Used only to diagnose refusals precisely; the sign
    mask of such a tensor is recoverable, but a per-tensor scale cannot
    carry the scale grid."""
    if raw.ndim != 2 or raw.shape[1] < group:
        return False
    rows = raw[:: max(1, raw.shape[0] // sample_rows)][:sample_rows]
    for row in rows:
        for c0 in range(0, row.shape[0] - group + 1, group):
            u = np.unique(row[c0:c0 + group])
            pos = u[u > 0]
            neg = u[u < 0]
            if len(pos) > 1 or len(neg) > 1:
                return False
            if len(pos) and len(neg) and not np.isclose(
                    pos[0], -neg[0], rtol=1e-3):
                return False
    return True


def decode_binary_affine(raw: np.ndarray, groups: tuple = GROUP_SIZES
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """Decode a (out_features, in_features) float tensor stored as
    group-scaled affine binary into (sign mask int8 {0,1}, scale
    (out, in/G) float32, bias (out, in/G) float32, G), or None.

    Affine-binary storage (e.g. FBI-LLM's folded BinaryLinearWscales:
    bias +/- scale, folded from sign()) holds exactly two values per
    group of G input positions, with no zero bucket required and the
    two levels not necessarily symmetric about zero: sign() never emits
    exact zero, so this shape never overlaps decode_ternary's or
    decode_group_ternary's {-s, 0, +s} requirement; it only runs once
    those have already returned None. The largest consistent whole-row
    group (one scale per output channel, FBI-LLM's 'row' scaling
    pattern) is tried first, then the same sub-row candidates
    decode_group_ternary uses. Only row-grouped and per-tensor scaling
    are detected; a scale varying per input feature across output rows
    (FBI-LLM's 'column' pattern) is a different storage shape this
    ladder does not attempt.
    """
    if raw.dtype == np.uint8 or raw.ndim != 2:
        return None
    x = np.asarray(raw, dtype=np.float32)
    n_out, n_in = x.shape
    candidates = (n_in,) + tuple(g for g in groups if g < n_in and n_in % g == 0)
    for g in candidates:
        blk = x.reshape(n_out, n_in // g, g)
        lo = blk.min(axis=2)
        hi = blk.max(axis=2)
        if np.any(lo == hi):
            continue  # a group with only one distinct value isn't binary
        if np.all((blk == lo[:, :, None]) | (blk == hi[:, :, None])):
            scale = ((hi - lo) / 2.0).astype(np.float32)
            bias = ((hi + lo) / 2.0).astype(np.float32)
            sign = (blk == hi[:, :, None]).astype(np.int8).reshape(n_out, n_in)
            return sign, scale, bias, g
    return None


def decode_binary_sign_sibling(raw: np.ndarray, wscale: np.ndarray, wbias: np.ndarray
                               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a latent (never-folded) weight tensor plus its sibling
    `wscale`/`wbias` tensors into (sign mask int8 {0,1}, scale, bias).

    This is FBI-LLM's actual released convention, confirmed against a
    real checkpoint (`LiqunMa/FBI-LLM_130M`) -- NOT the folded
    `decode_binary_affine` pattern originally assumed. The stored
    `weight` is the continuous training-time latent (every element
    distinct, never collapsed to two values); the binarization
    (`sign()`) and the learned affine (`wscale`/`wbias`) are applied at
    forward time, same as `BinaryLinearWscales.forward` in FBI-LLM's
    training code. `wscale`/`wbias` are stored shape (1, in_features)
    -- confirmed on the real checkpoint's asymmetric layers (gate_proj,
    down_proj) that this is per INPUT FEATURE, broadcast over every
    output row, not per output channel. That is the *opposite* IR axis
    from decode_binary_affine's row/per-tensor case: see
    `WeightTensor.scale_axis` and
    docs/binary_and_matmulfree_investigation.md.

    Unlike every other decoder in this ladder, there is no pattern to
    search for: the checkpoint names the affine parameters explicitly
    (the same sibling-tensor convention as BitNet's `.weight_scale`),
    so this is a direct read, not an inference. `raw` is not
    pattern-matched at all -- the caller is responsible for only
    calling this when the `.wscale`/`.wbias` siblings are present.

    `sign(0)` (raw exactly 0) maps to the low branch (bias-scale); this
    never occurred on the real checkpoint checked, so it is a
    documented simplification, not a verified convention.
    """
    sign = (np.asarray(raw) >= 0).astype(np.int8)
    return sign, np.asarray(wscale, dtype=np.float32), np.asarray(wbias, dtype=np.float32)


def absmean_quantize(raw: np.ndarray) -> tuple[np.ndarray, float]:
    """The b1.58 inference-time transform for QAT master weights:
    scale = mean|W|, W = clip(round(W / scale), -1, +1)."""
    scale = float(np.abs(raw).mean())
    if scale == 0.0:
        return np.zeros(raw.shape, dtype=np.int8), 1.0
    W = np.clip(np.rint(raw / scale), -1, 1).astype(np.int8)
    return W, scale


def _decode_ternary_tensor(
    raw: np.ndarray, quantize: str | None,
) -> tuple[np.ndarray, float, np.ndarray | None] | None:
    """The one ternary decode ladder every architecture's weight loader
    runs a stored tensor through: packed uint8 or plain ternary float
    (decode_ternary), then group-scaled ternary (decode_group_ternary),
    then -- if quantize="absmean" -- the b1.58 QAT transform. Shared by
    load_weights (llama family) and _load_hgrn_bit_weights so a fix or
    a new rung lands for every architecture at once, not just whichever
    one someone happened to be looking at.

    Returns (W_out_in int8, embedded_scale, group_scale) or None if
    nothing matched. group_scale is the (in_features/G, out_features)
    per-group array when decode_group_ternary matched (the caller
    attaches it to WeightTensor.scale), else None; embedded_scale is
    always a plain float (1.0 whenever group_scale is set), so
    `scales[...]` means the same per-tensor multiplier regardless of
    which rung matched.
    """
    decoded = decode_ternary(raw)
    group_scale = None
    if decoded is None:
        grouped = decode_group_ternary(raw)
        if grouped is not None:
            W_g, s_g, _ = grouped
            decoded, group_scale = (W_g, 1.0), s_g.T
    if decoded is None and quantize == "absmean":
        decoded = absmean_quantize(raw)
    if decoded is None:
        return None
    W_out_in, embedded_scale = decoded
    return W_out_in, embedded_scale, group_scale


def load_weights(repo_id: str = "microsoft/bitnet-b1.58-2B-4T",
                 progress: bool = True,
                 quantize: str | None = None,
                 ) -> tuple[ModelIR, TransformerArch, dict[str, float]]:
    """Full ternary-weight IR + per-tensor scales from the safetensors
    payload (downloaded via huggingface_hub.snapshot_download, cached in
    ~/.cache/huggingface/, unless `repo_id` is already a local directory
    containing config.json + *.safetensors -- e.g. the output of
    tools/convert_pickle_checkpoint.py for a release that ships pickle
    .bin weights, which this function never reads directly).

    Every stored tensor goes through the ternary decode ladder (packed
    uint8, then ternary-valued float); a tensor that is neither is kept
    as a loudly-flagged placeholder unless quantize="absmean" is passed,
    which applies the b1.58 inference-time transform to QAT master
    weights instead.

    Returns (model, arch, scales_by_layer) where scales_by_layer maps
    each layer name to its dequantization multiplier: W_effective =
    W_ternary * scale. Packed checkpoints store the transformers-bitnet
    sibling ".weight_scale", which that integration applies as a
    divisor; it is converted to the multiplier convention here, so the
    dict means one thing across storage formats.
    """
    if quantize not in (None, "absmean"):
        raise ValueError(f"unknown quantize mode {quantize!r}")

    local_dir = Path(repo_id)
    if local_dir.is_dir():
        cfg_probe = json.loads((local_dir / "config.json").read_text())
    else:
        cfg_probe = _fetch_config(repo_id)
    if cfg_probe.get("model_type") == "hgrn_bit":
        return _load_hgrn_bit_weights(repo_id, progress=progress, quantize=quantize)

    import torch
    from safetensors import safe_open

    if local_dir.is_dir():
        snapshot_dir = local_dir
        arch_name = local_dir.name.replace("-", "_")
    else:
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(
            repo_id=repo_id,
            allow_patterns=["*.safetensors", "*.json"],
        )
        snapshot_dir = Path(snapshot)
        arch_name = repo_id.split("/")[-1].replace("-", "_")

    cfg = json.loads((snapshot_dir / "config.json").read_text())
    arch = parse_hf_config(cfg, name=arch_name)

    # Build the IR skeleton; we fill in real weights below.
    model = build_ir_from_arch(arch)
    by_name = {l.name: l for l in model.layers}

    # Map IR layer names back to the HF parameter prefixes so we can pull
    # the right stored weight + scale for each: <module path>.weight
    # (+ .weight_scale), the module paths from block_projections.
    layer_to_hf: dict[str, tuple[str, int, int]] = {}
    for b in range(arch.num_hidden_layers):
        for lname, path, n, m in block_projections(arch, b):
            layer_to_hf[lname] = (path, n, m)
    layer_to_hf["lm_head"] = ("lm_head", arch.hidden_size, arch.vocab_size)

    scales: dict[str, float] = {}
    safetensors_files = sorted(snapshot_dir.glob("*.safetensors"))
    if not safetensors_files:
        raise RuntimeError(f"no safetensors found under {snapshot_dir}")

    # Build a name -> file index from the safetensors metadata.
    name_to_file: dict[str, Path] = {}
    for sf in safetensors_files:
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():
                name_to_file[k] = sf

    missing = [n for n, (p, _, _) in layer_to_hf.items()
               if n != "lm_head" and f"{p}.weight" not in name_to_file]
    if missing:
        raise RuntimeError(
            f"{repo_id}: {len(missing)} projection tensors not found under "
            f"the frontend's naming map (first: {missing[0]})")

    n_done = 0
    n_total = len(layer_to_hf)
    for ir_name, (hf_prefix, n, m) in layer_to_hf.items():
        weight_key = f"{hf_prefix}.weight"
        scale_key = f"{hf_prefix}.weight_scale"
        if weight_key not in name_to_file:
            # Tied lm_head: try the embedding key. If that is missing too,
            # the head is aliased at runtime and never stored; keep a
            # placeholder since the area model only reads dimensions.
            if ir_name == "lm_head" and arch.vocab_size:
                alt = f"{arch.hf_prefix}.embed_tokens.weight"
                if alt in name_to_file:
                    weight_key = alt
                    scale_key = f"{arch.hf_prefix}.embed_tokens.weight_scale"
            if weight_key not in name_to_file:
                _warn_placeholder(ir_name, "not stored in safetensors (tied)")
                scales[ir_name] = 1.0
                n_done += 1
                continue

        with safe_open(name_to_file[weight_key], framework="pt") as f:
            t = f.get_tensor(weight_key)
            if t.dtype == torch.uint8:
                raw = t.cpu().numpy()
            else:
                raw = t.to(dtype=torch.float32).cpu().numpy()
            decoded = None
            group_bias = None
            scale_axis = "output"
            scheme = QuantScheme.TERNARY
            wscale_key = f"{hf_prefix}.wscale"
            wbias_key = f"{hf_prefix}.wbias"
            if wscale_key in name_to_file and wbias_key in name_to_file:
                # FBI-LLM's unfolded BinaryLinearWscales convention (see
                # decode_binary_sign_sibling): raw is the continuous
                # latent, not pattern-matched against the usual ladder.
                with safe_open(name_to_file[wscale_key], framework="pt") as g:
                    ws = g.get_tensor(wscale_key).to(dtype=torch.float32).cpu().numpy()
                with safe_open(name_to_file[wbias_key], framework="pt") as g:
                    wb = g.get_tensor(wbias_key).to(dtype=torch.float32).cpu().numpy()
                sign, s_sib, b_sib = decode_binary_sign_sibling(raw, ws, wb)
                decoded = (sign, 1.0, s_sib.T)
                group_bias = b_sib.T   # (in_features, 1)
                scale_axis = "input"
                scheme = QuantScheme.BINARY
            if decoded is None:
                decoded = _decode_ternary_tensor(raw, None)
            if decoded is None:
                # before absmean, which would accept any tensor
                binary = decode_binary_affine(raw)
                if binary is not None:
                    sign, s_g, b_g, _ = binary
                    decoded = (sign, 1.0, s_g.T)        # (input groups, outputs)
                    group_bias = b_g.T
                    scheme = QuantScheme.BINARY
            if decoded is None:
                decoded = _decode_ternary_tensor(raw, quantize)
            if decoded is None:
                why = (f"stored non-ternary, non-binary ({t.dtype}); pass "
                       f"quantize='absmean' if this checkpoint holds "
                       f"QAT master weights")
                _warn_placeholder(ir_name, why)
                scales[ir_name] = 1.0
                n_done += 1
                continue
            W_out_in, embedded_scale, group_scale = decoded
            # Stored layout is (out_features, in_features); transpose to
            # the IR convention (input_dim, output_dim).
            W = np.ascontiguousarray(W_out_in.T, dtype=np.int8)     # one byte per weight
            if W.shape != (n, m):
                raise RuntimeError(
                    f"{ir_name}: decoded shape {W.shape} != expected "
                    f"{(n, m)} from config.json")
            sibling_scale = 1.0
            if scale_key in name_to_file:
                with safe_open(name_to_file[scale_key], framework="pt") as g:
                    s_t = g.get_tensor(scale_key).flatten()
                    sibling_scale = float(
                        s_t[0].to(dtype=torch.float32).item())
            # The sibling tensor is a divisor in the transformers-bitnet
            # integration; the embedded float scale is a multiplier.
            scales[ir_name] = embedded_scale / sibling_scale

        layer = by_name[ir_name]
        layer.weights["weight"] = WeightTensor(
            name="weight", data=W, scheme=scheme,
            scale=group_scale, bias=group_bias, scale_axis=scale_axis,
        )

        n_done += 1
        if progress and (n_done % 20 == 0 or n_done == n_total):
            print(f"  loaded {n_done}/{n_total} layers", flush=True)

    return model, arch, scales


def _load_hgrn_bit_weights(repo_id: str, progress: bool = True,
                           quantize: str | None = None,
                           ) -> tuple[ModelIR, HGRNBitArch, dict[str, float]]:
    """load_weights' HGRN-bit path: every BitLinear weight (including
    embeddings and lm_head, unlike the llama family) is a continuous
    QAT master weight -- confirmed against the real
    ridger/MMfreeLM-370M checkpoint, where every projection, not just
    some, reproduces a clean {-1,0,+1} ~33/33/33 split under the
    absmean transform. Dispatched from load_weights when
    config.json's model_type is "hgrn_bit"; see HGRNBitArch and
    hgrn_bit_block_projections for why the projection set and
    dimensions differ from the llama family.
    """
    import torch
    from safetensors import safe_open

    local_dir = Path(repo_id)
    if local_dir.is_dir():
        snapshot_dir = local_dir
        name = local_dir.name.replace("-", "_")
    else:
        from huggingface_hub import snapshot_download
        snapshot_dir = Path(snapshot_download(
            repo_id=repo_id, allow_patterns=["*.safetensors", "*.json"]))
        name = repo_id.split("/")[-1].replace("-", "_")

    cfg = json.loads((snapshot_dir / "config.json").read_text())
    arch = parse_hgrn_bit_config(cfg, name=name)
    model = build_hgrn_bit_ir(arch)
    by_name = {l.name: l for l in model.layers}

    layer_to_hf: dict[str, str] = {"embed": f"{arch.hf_prefix}.embeddings",
                                   "lm_head": "lm_head"}
    for b in range(arch.num_hidden_layers):
        for lname, path, _, _ in hgrn_bit_block_projections(arch, b):
            layer_to_hf[lname] = path

    safetensors_files = sorted(snapshot_dir.glob("*.safetensors"))
    if not safetensors_files:
        raise RuntimeError(f"no safetensors found under {snapshot_dir}")
    name_to_file: dict[str, Path] = {}
    for sf in safetensors_files:
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():
                name_to_file[k] = sf

    missing = [n for n, p in layer_to_hf.items() if f"{p}.weight" not in name_to_file]
    if missing:
        raise RuntimeError(
            f"{repo_id}: {len(missing)} projection tensors not found under "
            f"the frontend's naming map (first: {missing[0]})")

    scales: dict[str, float] = {}
    n_done, n_total = 0, len(layer_to_hf)
    for ir_name, hf_path in layer_to_hf.items():
        weight_key = f"{hf_path}.weight"
        layer = by_name[ir_name]
        n, m = layer.input_dim, layer.output_dim

        with safe_open(name_to_file[weight_key], framework="pt") as f:
            t = f.get_tensor(weight_key)
            raw = t.to(dtype=torch.float32).cpu().numpy()
            decoded = _decode_ternary_tensor(raw, quantize)
            if decoded is None:
                why = (f"stored non-ternary ({t.dtype}); pass "
                       f"quantize='absmean' if this checkpoint holds "
                       f"QAT master weights")
                _warn_placeholder(ir_name, why)
                scales[ir_name] = 1.0
                n_done += 1
                continue
            W_decoded, embedded_scale, group_scale = decoded
            if ir_name == "embed":
                # Stored (vocab, hidden) = (input_dim, output_dim)
                # already in this layer's IR convention -- it is a
                # lookup table (row = token id), not a Linear operand,
                # so unlike every other projection here it needs no
                # transpose. group_scale's (in/G, out) orientation above
                # assumes the transposed convention every other branch
                # uses, so it would be mis-oriented here; none of the
                # real checkpoints hit this (embed always needs
                # quantize="absmean", never decode_group_ternary -- see
                # docs/matmulfree_hgrn_bit_investigation.md), so this is
                # refused rather than silently stored wrong-axis.
                if group_scale is not None:
                    raise NotImplementedError(
                        "embed decoded as group-scaled ternary -- "
                        "group_scale's axis convention is not valid for "
                        "the untransposed embedding table")
                W = np.ascontiguousarray(W_decoded, dtype=np.int8)
            else:
                W = np.ascontiguousarray(W_decoded.T, dtype=np.int8)
            if W.shape != (n, m):
                raise RuntimeError(
                    f"{ir_name}: decoded shape {W.shape} != expected "
                    f"{(n, m)} from config.json")
            scales[ir_name] = embedded_scale

        layer.weights["weight"] = WeightTensor(
            name="weight", data=W, scheme=QuantScheme.TERNARY,
            scale=group_scale,
        )
        n_done += 1
        if progress and (n_done % 20 == 0 or n_done == n_total):
            print(f"  loaded {n_done}/{n_total} layers", flush=True)

    return model, arch, scales


def validate_unpack_against_transformers() -> None:
    """Round-trip check our unpack against transformers' own pack_weights /
    unpack_weights on a synthetic tensor. Catches packing-convention bugs
    in seconds without needing the full repo download."""
    import torch
    from transformers.integrations.bitnet import pack_weights, unpack_weights

    rng = np.random.default_rng(42)
    n_packed = 64  # -> n_unpacked = 256 along axis 0
    m = 8
    src = rng.choice([-1, 0, 1], size=(n_packed * 4, m), p=[0.35, 0.3, 0.35]).astype(np.int8)
    src_t = torch.from_numpy(src.astype(np.int64))

    # Pack via PyTorch's reference, unpack via our numpy implementation.
    packed_t = pack_weights(src_t.clone())
    packed_np = packed_t.cpu().numpy()
    rt = unpack_ternary_uint8(packed_np)
    if not np.array_equal(rt, src):
        mismatch = np.argwhere(rt != src)
        raise AssertionError(
            f"unpack mismatch vs transformers pack_weights in "
            f"{len(mismatch)} positions; first: rt={rt[tuple(mismatch[0])]} "
            f"src={src[tuple(mismatch[0])]}"
        )

    # And compare to transformers' own unpack to make sure they agree.
    pt_unpacked = unpack_weights(packed_t, dtype=torch.int8).cpu().numpy()
    if not np.array_equal(rt, pt_unpacked):
        raise AssertionError("our unpack disagrees with transformers.unpack_weights")

    print("unpack round-trip ok ({} x {} ternary values, "
          "matches transformers.pack_weights / unpack_weights)".format(*src.shape))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    validate_unpack_against_transformers()
    if len(sys.argv) > 1 and sys.argv[1] == "weights":
        repo = sys.argv[2] if len(sys.argv) > 2 else "microsoft/bitnet-b1.58-2B-4T"
        m, a, s = load_weights(repo)
        print(f"loaded {a.name}: {a.num_hidden_layers} layers, "
              f"{sum(L.input_dim*L.output_dim for L in m.layers)/1e6:.1f}M weights")
    else:
        m, a = load_config()
        print(f"config-only IR: {a}")
        print(f"  total LINEAR weights = "
              f"{sum(L.input_dim*L.output_dim for L in m.layers)/1e9:.3f}B")
