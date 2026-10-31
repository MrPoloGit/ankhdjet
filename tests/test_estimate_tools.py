"""The estimator frontends at the pip envelope: the cross-PDK
comparison and the fit search run to completion on the bundled
descriptors with no checkpoint and no repository collateral."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ankhdjet.estimate.compare import main as compare_main
from ankhdjet.estimate.fit import main as fit_main

pytestmark = pytest.mark.package


def test_compare_runs_on_synthetic_demo(capsys):
    assert compare_main([]) == 0
    out = capsys.readouterr().out
    assert "sky130_v4" in out and "asap7" in out


def _multibit(bits, cols):
    from ankhdjet.estimate.area_model import ArrayPlan
    from ankhdjet.pdks import discover_precisions
    return ArrayPlan(discover_precisions()["multibit"], bits=bits, cols_per_lane=cols)


def test_storage_estimate_from_generic_figures(capsys):
    from ankhdjet.estimate.area_model import WeightGroup, estimate_storage
    from ankhdjet.estimate.report import main as report_main
    from ankhdjet.pdks import discover_pdks
    pdks = discover_pdks()
    groups = [WeightGroup("weights", 10**9, _multibit(4.0, 32))]
    s = estimate_storage(groups, pdks["asap7"], cell_um2=0.003, array_eff=0.5)
    assert s.cells_um2 == pytest.approx(1e9 * 4.0 * 0.003)
    assert s.cells_um2 + s.bitline_um2 == pytest.approx(1e9 * 4.0 * 0.003 / 0.5)
    assert s.array_overhead_um2 == 0.0
    assert s.lanes == 122071
    # a plain 4 x 8 multiply-accumulate lane, measured at 45.3 um^2 on ASAP7
    assert s.lane_um2 / s.lanes == pytest.approx(45.3, rel=0.02)
    assert pdks["generic_6nm"].rom_bit_um2 == 0.0030 and pdks["generic_28nm"].rom_bit_um2 == 0.014
    with pytest.raises(ValueError):
        estimate_storage(groups, pdks["gf180"])
    assert report_main(["--pdk", "asap7", "--total-weights", "1e9", "--weight-bits", "4"]) == 0
    assert "TOTAL" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        report_main(["--pdk", "asap7", "--total-weights", "1e9"])


def test_counted_periphery_sits_near_published_rom_efficiency():
    from ankhdjet.estimate.area_model import WeightGroup, estimate_storage
    from ankhdjet.pdks import discover_pdks
    s = estimate_storage([WeightGroup("weights", 10**9, _multibit(1.0, 32))], discover_pdks()["asap7"])
    eff = s.cells_um2 / (s.cells_um2 + s.bitline_um2)
    assert 0.5 < eff < 0.65


def test_lookup_group_has_no_lanes():
    from ankhdjet.estimate.area_model import ArrayPlan, WeightGroup, estimate_storage
    from ankhdjet.pdks import discover_pdks, discover_precisions
    plan = ArrayPlan(discover_precisions()["multibit"], bits=8.0, lanes=False)
    s = estimate_storage([WeightGroup("table", 10**6, plan)], discover_pdks()["asap7"])
    assert s.lanes == 0 and s.lane_um2 == 0.0


def test_fit_runs_at_tiny_budget(capsys):
    assert fit_main(["--die-budget-mm2", "2"]) == 0
    out = capsys.readouterr().out
    assert "Die budget: 2.0 mm^2" in out
