"""Estimate any HuggingFace model on any PDK in pdk/*.yaml: area report
plus bracketed throughput for the formats the compile path takes, and a
storage report from a bare weight count at any precision. A group file
gives the same area report for any checkpoint at any precision, from its
tensor headers.

First-principles derivation: every architectural decision (tile_cols,
attention engine size, clock domains) is computed from the workload +
PDK; the user supplies only the model + node + die budget. The only
sweep is over the physical-uncertainty bracket (low/mid/high alpha
from OpenROAD CTS+STA) at fixed architecture.

Usage:
    ankhdjet estimate -- --pdk asap7
    ankhdjet estimate -- --pdk generic_6nm \\
        --repo-id microsoft/bitnet-b1.58-2B-4T --kv-context 4096
    ankhdjet estimate -- --list-pdks
    ankhdjet estimate -- --pdk asap7 --total-weights 8e9 --weight-bits 6
    ankhdjet estimate -- --pdk asap7 --repo-id <hf id> --groups groups.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ankhdjet.estimate.area_model import (
    PDK, ArrayPlan, WeightGroup, compile_precision, estimate_pipeline, estimate_storage,
)
from ankhdjet.backend.verilog import PipelineConfig
from ankhdjet.estimate.tensors import (
    cached_bytes_per_token, load_rules, model_from_tensors, tensor_shapes,
)
from ankhdjet.frontend.hf import _fetch_config, load_config
from ankhdjet.estimate.throughput_calibration import apply_bracket, load_calibrated


from ankhdjet.pdks import discover_pdks, discover_precisions

STORAGE_COLS_PER_LANE = 32
GROUPS_TILE_COLS = 16


def print_area(r, budget_mm2: float) -> None:
    """The area layout every full report shares."""
    def line(label: str, um2: float) -> None:
        print(f"  {label:<23}: {um2/1e6:>8.2f}  ({100*um2/r.total_um2:.1f}%)")

    print("Area breakdown (mm^2):")
    line("CiROM cells", r.cells_subtotal_um2)
    line("Peripherals", r.peripherals_subtotal_um2)
    line("  bitline periphery", r.bitline_um2)
    line("  lanes", r.lane_um2)
    line("  requantizers", r.requant_um2)
    line("  array overhead", r.array_overhead_um2)
    line("KV cache SRAM", r.kv_cache_um2)
    line("Attention engine", r.attention_um2)
    line("Die overhead", r.die_overhead_um2)
    over = "; exceeds the stated die budget" if r.total_mm2 > budget_mm2 else ""
    print(f"  TOTAL                  : {r.total_mm2:>8.2f} mm^2 "
          f"({100*r.total_mm2/budget_mm2:.1f}% of {budget_mm2:.0f} mm^2 die{over})")


def print_sources(args, pdk: PDK, plans: list[ArrayPlan]) -> None:
    """Where the report's cell, bitline and lane figures came from."""
    fields = sorted({p.precision.cell for p in plans})
    cell = (f"{args.cell_um2:g} um^2 from --cell-um2" if args.cell_um2 else
            ", ".join(f"{f} {getattr(pdk, f):g} um^2 from the {pdk.name} descriptor" for f in fields))
    bitlines = (f"array efficiency {args.array_eff:g} from --array-eff" if args.array_eff
                else "counted gates")
    fixed = sorted({p.precision.name for p in plans if p.precision.lane_gates})
    lanes = f"fixed gates of {', '.join(fixed)}" if fixed else "accumulator and multiplier gates"
    print(f"Sources: cell {cell}; bitlines {bitlines}; lanes {lanes}")


def print_restricted(pdk: PDK, plans: list[ArrayPlan]) -> None:
    if pdk.restricted or any(p.precision.restricted for p in plans):
        print("Figures from a restricted pack, not publicly reproducible")


def kv_size(args, model, config: dict, blocks: int, heads: int, head_dim: int) -> tuple[int, str]:
    """Bytes a token adds to the KV cache, and where the figure came from."""
    if args.kv_bytes_per_token:
        return args.kv_bytes_per_token, "--kv-bytes-per-token"
    cached = cached_bytes_per_token(model)
    if cached:
        return cached, "the checkpoint's cached projections"
    return blocks * config.get("num_key_value_heads", heads) * 2 * head_dim, "the config's attention heads"


def print_groups(args, pdk: PDK) -> int:
    """The area report for any checkpoint at any precision: arrays from its
    tensor headers, plans from the group file, KV and attention sized at the
    model's position limit unless --kv-context says otherwise."""
    rules = load_rules(args.groups, discover_precisions())
    print(f"Reading {args.repo_id} tensor headers from HuggingFace ...")
    name = args.repo_id.split("/")[-1]
    model, plans, off_fabric = model_from_tensors(name, tensor_shapes(args.repo_id), rules)
    config = _fetch_config(args.repo_id)
    config = config.get("text_config", config)
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim") or config["hidden_size"] // heads
    blocks = config["num_hidden_layers"]
    kv_bytes, kv_source = kv_size(args, model, config, blocks, heads, head_dim)
    context = args.kv_context or config.get("max_position_embeddings", 0)
    if not context:
        raise SystemExit(f"{args.repo_id} names no position limit in its config, pass --kv-context")
    cfg = PipelineConfig(k_bits=args.k_bits, tile_cols=GROUPS_TILE_COLS, pipelined=True,
                         subcol_rows=args.subcol_rows)
    r = estimate_pipeline(
        model, cfg, pdk, kv_context_tokens=context, kv_bytes_per_token=kv_bytes,
        tile_cols=GROUPS_TILE_COLS, pipelined=True, head_dim=head_dim, n_heads=heads,
        n_transformer_blocks=blocks, plans=plans, state_bytes=args.state_bytes,
        cell_um2=args.cell_um2, array_eff=args.array_eff,
    )
    used = list(plans.values())
    weights = sum(l.input_dim * l.output_dim for l in model.layers)
    print_restricted(pdk, used)
    print(f"Model: {name}, {weights/1e9:,.2f} B fabric weights in {len(model.layers):,} tensors, "
          f"{len(off_fabric):,} tensors off the fabric")
    limit = "--kv-context" if args.kv_context else "the model's position limit"
    print(f"Target: {pdk.name} {pdk.process_nm:.0f} nm, {args.subcol_rows} rows per bitline, "
          f"KV context {context:,} tokens from {limit} ({kv_bytes * context / 1e6:,.1f} MB, "
          f"{kv_bytes:,} bytes per token from {kv_source})")
    print()
    print_area(r, args.die_budget_mm2)
    print()
    print_sources(args, pdk, used)
    return 0


def print_storage(args, pdk: PDK) -> int:
    """The weight-count report, for a model with no checkpoint in reach."""
    precision = discover_precisions()["multibit"]
    cols = args.cols_per_lane or STORAGE_COLS_PER_LANE
    plan = ArrayPlan(precision, bits=args.weight_bits, cols_per_lane=cols)
    s = estimate_storage([WeightGroup("weights", int(args.total_weights), plan)], pdk,
                         subcol_rows=args.subcol_rows, k_bits=args.k_bits,
                         cell_um2=args.cell_um2, array_eff=args.array_eff)
    print_restricted(pdk, [plan])
    print(f"Storage on {pdk.name}: {args.total_weights/1e9:,.1f} B weights at {args.weight_bits:g} bits, "
          f"{args.subcol_rows} rows, {cols} columns per lane")
    print(f"  ROM cells         : {s.cells_um2/1e6:>12,.1f} mm^2")
    print(f"  Bitline periphery : {s.bitline_um2/1e6:>12,.1f} mm^2")
    print(f"  Lanes             : {s.lane_um2/1e6:>12,.1f} mm^2 ({s.lanes:,} lanes)")
    print(f"  Array overhead    : {s.array_overhead_um2/1e6:>12,.1f} mm^2")
    print(f"  Die overhead      : {s.die_overhead_um2/1e6:>12,.1f} mm^2")
    print(f"  TOTAL             : {s.total_mm2:>12,.1f} mm^2 (weights only, no KV cache or attention)")
    print_sources(args, pdk, [plan])
    return 0


def main(argv: list[str] | None = None) -> int:
    pdks = discover_pdks()

    ap = argparse.ArgumentParser(
        prog="ankhdjet estimate",
        description="Estimate any model on any PDK: area, with bracketed throughput where the compile path applies.")
    ap.add_argument("--pdk", default="asap7",
                    help=f"PDK name (one of: {', '.join(sorted(pdks))})")
    ap.add_argument("--repo-id", default="microsoft/bitnet-b1.58-2B-4T")
    ap.add_argument("--kv-context", type=int, default=0,
                    help="KV cache size in tokens, the model's position limit by default.")
    ap.add_argument("--die-budget-mm2", type=float, default=815.0)
    ap.add_argument("--list-pdks", action="store_true")
    ap.add_argument("--biroma", action="store_true",
                    help="Model BiROMA 2-weights-per-1T-cell encoding "
                         "(halves cell-array area term). Applies only inside "
                         "its 28-65 nm viability window; NO-GO at 130 nm.")
    ap.add_argument("--subcol-rows", type=int, default=64,
                    help="Rows per bitline (64 = as-built; 256 = "
                         "production-path geometry).")
    ap.add_argument("--k-bits", type=int, default=8,
                    help="Activation precision in bits (Microsoft BitNet "
                         "b1.58 reference is A8; some derivatives use A4 "
                         "for ~2x throughput on the same hardware).")
    ap.add_argument("--total-weights", type=float, default=0.0,
                    help="Estimate weight storage for this many weights at "
                         "any precision, with no model config. Needs --weight-bits.")
    ap.add_argument("--weight-bits", type=float, default=0.0,
                    help="Stored bits per weight for --total-weights.")
    ap.add_argument("--groups", default="",
                    help="Group file mapping checkpoint tensors to stored bits "
                         "and lanes, for an area report at any precision.")
    ap.add_argument("--kv-bytes-per-token", type=int, default=0,
                    help="KV cache bytes per token with --groups, overriding the "
                         "figure from the checkpoint's tensors or config.")
    ap.add_argument("--state-bytes", type=int, default=0,
                    help="Fixed state per sequence with --groups, kept beside the "
                         "KV cache, such as a linear-attention block's recurrent state.")
    ap.add_argument("--cols-per-lane", type=int, default=0,
                    help="Columns muxed onto one accumulate lane.")
    ap.add_argument("--cell-um2", type=float, default=0.0,
                    help="Area of one stored cell, overriding the pack's figure.")
    ap.add_argument("--array-eff", type=float, default=0.0,
                    help="Macro array efficiency, replacing the counted bitline "
                         "periphery and array overhead.")
    args = ap.parse_args(argv)

    if args.list_pdks:
        print(f"{'name':<18} {'process':>8}   notes")
        print("-" * 60)
        for name, p in sorted(pdks.items()):
            print(f"{name:<18} {p.process_nm:>6.0f}nm   "
                  f"clock_mhz={p.clock_mhz:.0f} cell_um2={p.bitcell_um2:.4f}")
        return 0

    if args.pdk not in pdks:
        print(f"unknown PDK '{args.pdk}'. Available: {', '.join(sorted(pdks))}",
              file=sys.stderr)
        return 2
    pdk = pdks[args.pdk]
    if args.total_weights:
        if not args.weight_bits:
            ap.error("--total-weights needs --weight-bits")
        return print_storage(args, pdk)
    if args.groups:
        return print_groups(args, pdk)
    if args.biroma:
        from ankhdjet.estimate.compare import biroma_applies
        args.biroma = biroma_applies(pdk, args.biroma)
    cal = load_calibrated()
    plan = ArrayPlan(compile_precision(), cols_per_lane=args.cols_per_lane)
    geometry = dict(plan=plan, cell_um2=args.cell_um2, array_eff=args.array_eff)

    print(f"Loading {args.repo_id} config from HuggingFace ...")
    model, arch = load_config(args.repo_id)
    kv_limit = "--kv-context" if args.kv_context else "the model's position limit"
    args.kv_context = args.kv_context or arch.max_position_embeddings
    n_params = sum(L.input_dim * L.output_dim for L in model.layers)
    fabric_params = sum(L.input_dim * L.output_dim for L in model.layers
                        if L.name != "lm_head")
    print(f"\nModel: {arch.name}")
    print(f"  hidden_size       = {arch.hidden_size}")
    print(f"  num_hidden_layers = {arch.num_hidden_layers}")
    print(f"  num_attention_heads = {arch.num_attention_heads} "
          f"(KV {arch.num_key_value_heads})")
    print(f"  head_dim          = {arch.head_dim}")
    print(f"  intermediate_size = {arch.intermediate_size}")
    print(f"  vocab_size        = {arch.vocab_size}")
    if arch.layer_types:
        print(f"  attention         = hybrid: {arch.n_full_attention_layers} full-attention blocks with a KV cache, "
              f"{arch.n_linear_attention_layers} linear-attention blocks with a fixed recurrent state")
    print(f"  ternary fabric weights = {fabric_params/1e9:.3f} B (mask-programmed on CiROM)")

    # one byte per cached element; only the full-attention blocks keep a cache
    kv_bytes_per_tok = (
        arch.n_full_attention_layers * arch.num_key_value_heads * 2 * arch.head_dim * 1
    )
    state_bytes = arch.linear_state_values

    print(f"\nTarget: {pdk.name} {pdk.process_nm:.0f} nm, "
          f"die budget {args.die_budget_mm2:.0f} mm^2, "
          f"KV context {args.kv_context:,} tokens from {kv_limit} "
          f"({kv_bytes_per_tok * args.kv_context / 1e6:.1f} MB"
          + (f" + {state_bytes / 1e6:.1f} MB recurrent state" if state_bytes else "") + ")")

    # First-principles tile_cols selection: pick the smallest that fits
    # the die budget at the mid alpha bracket (more tiles = more
    # parallelism = higher throughput; area constraint sets the floor).
    candidates = [16, 32, 64, 128, 256, 512, 1024, 2048]
    p_mid = apply_bracket(pdk, cal, "mid")
    # BitNet ties lm_head to the bf16 embedding table (not ternary), so it
    # is off the hardwired fabric - matching ankhdjet.backend.macro_grid's
    # skip_layers, so the estimate and the emitted mask set agree on what is
    # actually mask-programmed.
    off_fabric = ("lm_head",)
    chosen_tc = None
    chosen_r = None
    for tc in candidates:
        cfg = PipelineConfig(k_bits=args.k_bits, tile_cols=tc, pipelined=True,
                             subcol_rows=args.subcol_rows)
        r = estimate_pipeline(
            model, cfg, p_mid,
            kv_context_tokens=args.kv_context,
            kv_bytes_per_token=kv_bytes_per_tok,
            tile_cols=tc, pipelined=True,
            head_dim=arch.head_dim,
            n_heads=arch.num_attention_heads,
            n_transformer_blocks=arch.num_hidden_layers,
            biroma=args.biroma,
            off_fabric_layers=off_fabric,
            state_bytes=state_bytes,
            **geometry,
        )
        if chosen_r is None:
            chosen_tc, chosen_r = tc, r  # minimum-area configuration
        if r.total_mm2 <= args.die_budget_mm2:
            chosen_tc, chosen_r = tc, r
            break

    # Bracket throughput over alpha low/mid/high at the chosen architecture.
    cfg = PipelineConfig(k_bits=args.k_bits, tile_cols=chosen_tc, pipelined=True,
                         subcol_rows=args.subcol_rows)
    rs = []
    for b in ("low", "mid", "high"):
        rs.append(estimate_pipeline(
            model, cfg, apply_bracket(pdk, cal, b),
            kv_context_tokens=args.kv_context,
            kv_bytes_per_token=kv_bytes_per_tok,
            tile_cols=chosen_tc, pipelined=True,
            off_fabric_layers=off_fabric,
            head_dim=arch.head_dim,
            n_heads=arch.num_attention_heads,
            n_transformer_blocks=arch.num_hidden_layers,
            biroma=args.biroma,
            state_bytes=state_bytes,
            **geometry,
        ))
    tps_sorted = sorted(r.tokens_per_second for r in rs)
    r_mid = rs[1]

    print()
    print("=" * 70)
    print(f"Compiled architecture (first-principles, no sweep parameters):")
    print(f"  tile_cols              : {chosen_tc} (minimum-area configuration)")
    print(f"  clock domains          : {r_mid.n_clock_domains} x "
          f"{r_mid.clock_domain_area_mm2:.2f} mm^2 (one per layer)")
    print()
    print_area(r_mid, args.die_budget_mm2)
    if r_mid.off_fabric_params:
        print(f"  (off-fabric            : {r_mid.off_fabric_params/1e6:>7.1f} M params "
              f"[{', '.join(r_mid.off_fabric_layers)}] not ternary; "
              f"excluded from the hardwired die above)")
    print_sources(args, pdk, [plan])
    print()
    if not args.cols_per_lane:
        print("Throughput:")
        print(f"  Effective clock        : {r_mid.effective_clock_mhz:>6.0f} MHz "
              f"(ideal {r_mid.clock_mhz:.0f} MHz)")
        print(f"  Cycles / token         : {r_mid.cycles_per_token}")
        print(f"  Tokens/sec (low/mid/high alpha bracket): "
              f"{tps_sorted[0]:,.0f} / {tps_sorted[1]:,.0f} / {tps_sorted[2]:,.0f}")
        print()
    print("All architectural choices (tile_cols, attention engine, clock domains)")
    print("derived from workload + PDK. Bracket reflects only physical uncertainty")
    print("(alpha from OpenROAD CTS+STA on 13 ORFS designs).")
    print()
    print("CAVEATS:")
    print("  * Pre-routing area + throughput. OpenROAD anchor goes through")
    print("    floorplan + place + CTS + STA but NOT global+detailed routing")
    print("    or power analysis; real silicon will see additional fmax loss")
    print("    from routing congestion + IR drop on a 815 mm^2 die.")
    if args.pdk in ("gf180", "asap7"):
        print(f"  * {args.pdk} parameters are scaled from SKY130 measurements,")
        print(f"    not directly characterized at the target node. Per-PDK")
        print(f"    re-characterization (BL discharge, SA mismatch, OpenROAD STA")
        print(f"    on real {args.pdk} libs) would tighten these numbers.")
    if args.biroma:
        print("  * BiROMA cell-array area halving requires a bidirectional")
        print("    bitcell. v3_biroma is built + DRC-clean at SKY130 only;")
        print("    GF180 / ASAP7 BiROMA is a forward-looking projection.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
