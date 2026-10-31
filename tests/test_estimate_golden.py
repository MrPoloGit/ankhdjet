"""The ternary area estimate of every bundled PDK at a reference shape, pinned.

A change to the area model shows up as a reviewed change to
tests/data/estimate_golden.json. Regenerate the data with

    python tests/test_estimate_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ankhdjet.backend.verilog import PipelineConfig
from ankhdjet.estimate.area_model import estimate_pipeline
from ankhdjet.frontend.hf import build_ir_from_arch, parse_hf_config
from ankhdjet.pdks import discover_pdks

pytestmark = pytest.mark.package

GOLDEN = REPO_ROOT / "tests" / "data" / "estimate_golden.json"
SHAPE = dict(
    hidden_size=2560, intermediate_size=6912, num_hidden_layers=30,
    num_attention_heads=20, num_key_value_heads=5, vocab_size=128256,
    max_position_embeddings=4096,
)
ROWS = (64, 256)
TILE_COLS = 16
KV_CONTEXT = 4096


def estimate(pdk, rows: int, biroma: bool) -> dict:
    arch = parse_hf_config(SHAPE, name="golden")
    cfg = PipelineConfig(k_bits=8, tile_cols=TILE_COLS, pipelined=True, subcol_rows=rows)
    r = estimate_pipeline(
        build_ir_from_arch(arch), cfg, pdk,
        kv_context_tokens=KV_CONTEXT,
        kv_bytes_per_token=arch.n_full_attention_layers * arch.num_key_value_heads * 2 * arch.head_dim,
        tile_cols=TILE_COLS, pipelined=True,
        head_dim=arch.head_dim, n_heads=arch.num_attention_heads,
        n_transformer_blocks=arch.num_hidden_layers,
        biroma=biroma, off_fabric_layers=("lm_head",),
    )
    return dict(
        cells_um2=r.cells_subtotal_um2, peripherals_um2=r.peripherals_subtotal_um2,
        kv_um2=r.kv_cache_um2, attention_um2=r.attention_um2,
        die_overhead_um2=r.die_overhead_um2, total_um2=r.total_um2,
        cycles_per_token=r.cycles_per_token,
    )


def cases() -> dict:
    if not GOLDEN.exists():
        return {}
    return {f"{name}/{rows}/{'biroma' if biroma else 'plain'}": (name, rows, biroma)
            for name in sorted(json.loads(GOLDEN.read_text())["pdks"])
            for rows in ROWS for biroma in (False, True)}


@pytest.mark.parametrize("key", list(cases()))
def test_estimate_matches_golden(key):
    name, rows, biroma = cases()[key]
    got = estimate(discover_pdks()[name], rows, biroma)
    assert got == pytest.approx(json.loads(GOLDEN.read_text())["cases"][key], rel=1e-12)


def main() -> int:
    pdks = {name: p for name, p in discover_pdks().items() if not p.restricted}
    out = {"pdks": sorted(pdks), "cases": {}}
    for name, pdk in sorted(pdks.items()):
        for rows in ROWS:
            for biroma in (False, True):
                out["cases"][f"{name}/{rows}/{'biroma' if biroma else 'plain'}"] = estimate(pdk, rows, biroma)
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {GOLDEN} ({len(out['cases'])} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
