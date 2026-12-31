# MatMul-free LM (HGRN-bit) support: investigation and frontend

Scoping record for ingesting ridger/matmulfreellm's HGRN-bit family
(`ridger/MMfreeLM-370M`, with `MMfreeLM-1.3B`/`MMfreeLM-2.7B` as the
same architecture at larger scale) into ankhdjet. Written the same way
as any other frontend investigation here: check the real checkpoint
before trusting the paper, the training code, or an assumed config
shape.

## What this architecture actually is

`ridger/MMfreeLM-370M`'s `config.json`: `model_type: "hgrn_bit"`,
`architectures: ["HGRNBitForCausalLM"]`. It replaces self-attention
entirely with a linear-RNN mixer (HGRN: Hierarchically Gated Recurrent
Network) and uses a BitNet-style `BitLinear`/`FusedBitLinear` for
every matmul in the model, confirmed against both the real checkpoint
and the training repo (`ridgerchu/matmulfreellm`,
`mmfreelm/ops/fusedbitnet.py`, `mmfreelm/layers/hgrn_bit.py`,
`mmfreelm/models/hgrn_bit/modeling_hgrn_bit.py`).

### The quantization is not new — this is the important finding

The architecture looked, before checking, like it might need a new
decode scheme the way FBI-LLM did. It doesn't. Every weight tensor in
the real checkpoint — sampled directly via safetensors, not inferred —
is a continuous `bfloat16` value with hundreds of distinct values per
row, and applying BitNet b1.58's existing transform
(`scale = mean(abs(W))`, `W_ternary = clip(round(W/scale), -1, 1)`)
to each one produces a clean `{-1, 0, +1}` result with a ~33/33/33
split:

| Tensor | Shape | Raw unique (sampled) | absmean scale | frac(-1,0,+1) |
|---|---|---|---|---|
| `attn.f_proj.weight` | (1024,1024) | 1357 | 0.329 | .332/.330/.337 |
| `attn.g_proj.weight` | (1024,1024) | 1256 | 0.421 | .374/.255/.371 |
| `attn.i_proj.weight` | (1024,1024) | 1255 | 0.405 | .371/.267/.362 |
| `attn.o_proj.weight` | (1024,1024) | 1282 | 0.460 | .376/.250/.374 |
| `mlp.gate_proj.weight` | (5632,1024) | 1435 | 0.272 | .333/.335/.331 |
| `mlp.down_proj.weight` | (1024,2816) | 1461 | 0.290 | .335/.331/.334 |
| `embeddings.weight` | (32000,1024) | 2006 | 0.211 | .340/.323/.337 |
| `lm_head.weight` | (32000,1024) | 1317 | 0.565 | .327/.352/.321 |

Confirmed in the training repo too: `fusedbitnet.py`'s weight quant is
`scale = 1.0 / w.abs().mean().clamp_(min=1e-5); u =
(w*scale).round().clamp_(-1,1)/scale` — the same transform, exactly.
This is exactly ankhdjet's existing `quantize="absmean"` path
(`decode_ternary`/`decode_group_ternary` correctly return `None` on
these continuous tensors first; `absmean_quantize` is what recovers
them). **Notably more aggressive than BitNet b1.58**: embeddings and
`lm_head` are *also* ternary here — BitNet keeps both off-fabric
(tied, `bf16`). No new decoder was needed anywhere in this
investigation; the entire gap was architectural.

## The real architectural shape (not what the config alone suggests)

Confirmed against both the real checkpoint's tensor names and the
training repo's `modeling_hgrn_bit.py`/`hgrn_bit.py`:

- **No attention, no KV cache.** The mixer (`HGRNBitAttention` in the
  training code, named `attn` in the checkpoint despite not being
  attention) has four `BitLinear` projections — `f_proj`, `i_proj`,
  `g_proj`, `o_proj` — not q/k/v/o. `f`/`i`/`g_proj` go
  `hidden_size -> input_dim` (`input_dim = hidden_size * expand_ratio`,
  `expand_ratio=1` for 370M so `input_dim == hidden_size`); `o_proj`
  goes back `input_dim -> hidden_size`. The actual recursion
  (`f = sigmoid(f_proj(x))`, `i = swiglu(i_proj(x), 1-f)`,
  `state_t = f_t ⊙ state_{t-1} + i_t`, a gated-RMSNorm combine of
  `g_proj(x)` with the recurrent output, then `o_proj`) has no matmul
  in it and is not represented in the IR — the same "behavioral, not a
  LINEAR layer" treatment BitNet's attention softmax already gets.
- **The MLP has no `up_proj`.** `gate_proj` alone goes
  `hidden_size -> 2*intermediate_size`; its output is split in half
  and combined with `swiglu` before `down_proj` (`intermediate_size ->
  hidden_size`). `intermediate_size` is `null` in `config.json` by
  default and must be *resolved*. **Correction, caught by reading the
  training repo's source directly rather than trusting a one-model
  match:** the formula is `int(hidden_size * hidden_ratio * 2/3)`
  truncated, then rounded UP to the next multiple of 256 (a ceiling,
  quoting `HGRNBitMLP.__init__` verbatim: `intermediate_size =
  int(hidden_size*hidden_ratio*2/3); intermediate_size = 256 *
  ((intermediate_size + 256 - 1) // 256)`) — **not** round-to-nearest,
  which an earlier version of this code used. Round-to-nearest and
  ceiling happen to agree for 370M (2816) and 2.7B (6912), which is
  exactly why checking only 370M's real tensor didn't catch it; they
  disagree for 1.3B, where round-to-nearest silently gives 5376
  against the real checkpoint's actual `down_proj` shape of 5632
  (verified directly against the real tensor, not just re-derived).
  Fixed in `parse_hgrn_bit_config` and covered by a regression test
  (`test_real_1_3b_down_proj_shape_matches_ceiling_not_round`) that
  checks the real tensor shape specifically because this is the one
  size that distinguishes the two formulas.
- **Every `BitLinear` carries its own input RMSNorm** (`<proj>.norm.weight`
  sibling tensors in the checkpoint — `f_proj.norm.weight`,
  `gate_proj.norm.weight`, etc., one per projection, confirmed in
  `fusedbitnet.py`'s fused `layer_norm_linear_quant_fn`), plus
  block-level `attn_norm`/`mlp_norm` and a gated `g_norm`. None of
  these are modeled in the IR, deliberately: no existing architecture
  in this frontend loads norm weights into the IR at all (BitNet's own
  `attn_norm`/`mlp_norm` are equally absent) — only matmul-resident
  ternary weights are tracked, consistently.
- **Embeddings are ternary and get a real IR layer.** Unlike the llama
  family (`embed_tokens` is never loaded into the IR — every known
  ternary release keeps it tied/off-fabric), HGRN-bit's `embeddings`
  weight is itself absmean-ternary, confirmed above, so
  `build_hgrn_bit_ir` gives it a real `LayerType.EMBEDDING` entry — the
  first user of that enum value in this frontend.

## What was built

All in `ankhdjet/frontend/hf.py`, parallel to the existing
llama-family path (`TransformerArch`/`parse_hf_config`/
`block_projections`/`build_ir_from_arch`), not merged into it — the
shapes have almost nothing in common:

- `HGRNBitArch`: the HGRN-bit config subset, with `intermediate_size`
  resolution.
- `parse_hgrn_bit_config`: parses `config.json`, rejects anything whose
  `model_type` isn't `"hgrn_bit"`.
- `hgrn_bit_block_projections`: the 6 per-block `BitLinear` rows
  (`f`/`i`/`g`/`o_proj`, `gate_proj`, `down_proj`) with their real
  module paths and dimensions.
- `build_hgrn_bit_ir`: the IR skeleton — `embed` (EMBEDDING) + 6 ×
  `num_hidden_layers` (LINEAR) + `lm_head` (LINEAR).
- `load_config`/`load_weights` dispatch on `config.json`'s
  `model_type` ahead of the llama-family path; `load_weights`'s
  dispatch delegates to a new `_load_hgrn_bit_weights`, which reuses
  the *existing* `decode_ternary`/`decode_group_ternary`/
  `absmean_quantize` ladder unmodified — only the tensor-name mapping
  and the embed-layer's transpose handling (it's a lookup table,
  stored `(vocab, hidden)` already matching the IR's `(input_dim,
  output_dim)` convention — unlike every `Linear` projection, which is
  stored `(out, in)` and needs the usual transpose) are new.

## Validated against the real checkpoint

- **Config-only** (`load_config`): parses `ridger/MMfreeLM-370M`'s real
  `config.json`, resolves `intermediate_size=2816` exactly, builds 146
  IR layers (`1 + 24*6 + 1`), totaling 373.8M parameters by
  `input_dim*output_dim` — matching the model's "370M" name to
  naming-convention rounding.
- **Full weight decode** (`load_weights(..., quantize="absmean")`):
  all 146 layers decode as `QuantScheme.TERNARY` on the first real
  attempt after one bug fix (the `embed` layer's stored `(vocab,
  hidden)` layout was initially transposed like every other
  projection, which is wrong for a lookup table — caught immediately
  by the existing shape-mismatch check, not a silent error). Bit-exact
  cross-checked against an independent direct computation of the same
  absmean transform on five real tensors spanning every projection
  kind (`f_proj`, `gate_proj`, `down_proj`, `embed`, `lm_head`): exact
  sign-mask and scale match on all five.
- Both are permanent regressions in `tests/test_hgrn_bit_frontend.py`,
  gated on a local HF cache the same way the existing BitNet
  real-checkpoint tests are gated, skipping cleanly without it.

## Update (2026-10-05): P0-P2 closed

**P0 — 1.3B's real weights, not just its config.** Decoded via
`load_weights("ridger/MMfreeLM-1.3B", quantize="absmean")`: all 146
layers decode as `TERNARY`, bit-exact against an independent direct
absmean computation on real tensors (`f_proj`, `gate_proj`,
`down_proj`, `embed`, `lm_head`) — the same check 370M got, now
parametrized over both in
`test_real_weights_decode_bit_exact_against_direct_absmean`. This also
re-verified the `intermediate_size` fix end to end against real
tensor data, not just the formula.

**P1 — the recurrent state's area cost, scoped correctly.** Added
`HGRNBitArch.recurrent_state_values`: one `(num_heads, head_dim)`
vector per block — `num_hidden_layers * input_dim` scalars total,
confirmed against the training repo's `init_state`
(`param.new_zeros(batch_size, num_heads, head_dim)` — a vector, not
the matrix state gated-delta-net's linear attention keeps; see
`TransformerArch.linear_state_values` for that shape). This is the one
genuinely new area cost this architecture needs beyond the ternary
fabric weights — an SRAM/register analog of the KV cache attention
models use. **Deliberately not built**: a costing model for the
elementwise gating compute itself (sigmoid, swiglu, the gated
RMSNorm). Checked first: ankhdjet's area model costs *no* elementwise
activation/norm compute for *any* architecture today — BitNet's own
`swish` MLP activation and its `attn_norm`/`mlp_norm` RMSNorms aren't
costed either. Building a new sigmoid/RMSNorm engine for HGRN
specifically would be new, uncalibrated precision that no other
architecture in this codebase has, not parity with existing practice
— so it wasn't built. Short-conv state is excluded for the same reason
items always were: `use_short_conv: false` confirmed on all three
released sizes (370M/1.3B/2.7B).

**P2 — RTL validation, and it needed zero new files.** Because
HGRN-bit decodes to plain `QuantScheme.TERNARY` (not a new
quantization axis the way FBI-LLM's affine-binary case was),
ankhdjet's *existing*, unmodified `emit_layer_nor` +
`cirom_nor_tile.sv` compile its real matmuls correctly with no changes
at all. Validated against all 6 of block 0's real projections
(`f`/`i`/`g`/`o_proj`, `gate_proj`, `down_proj`) from the real 370M
checkpoint, sliced to 128×64 (the same Verilator literal-width
convention `test_bitnet_block0_all_projections.py` uses for BitNet):
**6/6 bit-exact** through the unmodified tile
(`tests/test_hgrn_bit_rtl.py`). This is the clearest evidence yet that
HGRN-bit's remaining gap is architecture glue and area modeling, not
hardware — the ternary fabric doesn't know or care that the weight
came from a recurrent mixer instead of attention.

**Still open:**
1. `emit_model`/`verify_model` (the full-model compile + independent
   disk audit FBI-LLM went through) has not been attempted for this
   architecture at all — likely to "just work" the same way the
   single-layer RTL did, given everything above, but unverified.
2. The recurrent state's area isn't wired into `area_model.py`'s
   actual estimator yet — `recurrent_state_values` exists and is
   tested in isolation, but nothing calls it the way `kv_um2` is
   computed from `TransformerArch`'s KV fields in the real area-model
   pipeline. That integration touches a large, BitNet-specific
   function and was deliberately not attempted without scoping it
   separately.
3. No chip-level/LibreLane work has been attempted for this
   architecture, unlike FBI-LLM.
