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


def test_group_file_reports_area_from_tensor_headers(tmp_path, monkeypatch, capsys):
    from ankhdjet.estimate import report
    groups = tmp_path / "groups.yaml"
    groups.write_text(
        '- match: "layers.9"\n  off_fabric: true\n'
        '- match: "mlp"\n  bits: 6\n  cols_per_lane: 8\n'
        '- match: "packed"\n  bits: 4\n  packing: 2\n  cols_per_lane: 8\n'
        '- match: "self_attn"\n  bits: 8\n'
        '- match: "embed_tokens"\n  bits: 8\n  lanes: false\n  requantize: false\n'
    )
    shapes = {
        "model.layers.0.self_attn.q_proj.weight": (512, 512),
        "model.layers.0.mlp.up_proj.weight": (2048, 512),
        "model.layers.0.mlp.down_proj.weight": (512, 2048),
        "model.embed_tokens.weight": (32000, 512),
        "model.layers.0.input_layernorm.weight": (512,),
        "model.layers.9.mlp.up_proj.weight": (2048, 512),
        "model.layers.0.bank.weight_packed": (512, 1024),
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": (576, 512),
    }
    config = dict(num_attention_heads=8, hidden_size=512, num_hidden_layers=1,
                  max_position_embeddings=2048)
    monkeypatch.setattr(report, "tensor_shapes", lambda repo: shapes)
    monkeypatch.setattr(report, "_fetch_config", lambda repo: config)
    assert report.main(["--pdk", "asap7", "--repo-id", "any/model", "--groups", str(groups),
                        "--subcol-rows", "256"]) == 0
    out = capsys.readouterr().out
    assert "KV context 2,048 tokens from the model's position limit" in out
    assert "576 bytes per token from the checkpoint's cached projections" in out
    assert "2 tensors off the fabric" in out and "TOTAL" in out and "lanes" in out
    assert f"{(512*512 + 2048*512*2 + 32000*512 + 512*2048 + 576*512)/1e9:,.2f} B fabric weights" in out
    assert "restricted" not in out


def test_readme_group_file_example_loads(tmp_path):
    import re
    from ankhdjet.estimate.tensors import load_rules
    from ankhdjet.pdks import discover_precisions
    readme = (REPO_ROOT / "ankhdjet" / "README.md").read_text()
    example = tmp_path / "groups.yaml"
    example.write_text(re.search(r"```yaml\n(.*?)```", readme, re.S).group(1))
    rules = load_rules(example, discover_precisions())
    assert len(rules) == 4 and rules[0].pattern.search("model.layers.0.mlp.up_proj.weight")
    assert rules[2].packing == 2 and rules[3].plan is None


def test_ternary_report_sizes_kv_at_the_model_limit(monkeypatch, capsys):
    from ankhdjet.estimate import report
    from ankhdjet.frontend.hf import build_ir_from_arch, parse_hf_config
    arch = parse_hf_config(dict(
        hidden_size=512, intermediate_size=1024, num_hidden_layers=2, num_attention_heads=8,
        vocab_size=8000, max_position_embeddings=2048), name="demo")
    monkeypatch.setattr(report, "load_config", lambda repo: (build_ir_from_arch(arch), arch))
    assert report.main(["--pdk", "asap7"]) == 0
    assert "KV context 2,048 tokens from the model's position limit" in capsys.readouterr().out
    assert report.main(["--pdk", "asap7", "--kv-context", "512"]) == 0
    assert "KV context 512 tokens from --kv-context" in capsys.readouterr().out


def test_plan_geometry_reaches_the_ternary_report(tmp_path, monkeypatch, capsys):
    from ankhdjet.estimate import report
    from ankhdjet.frontend.hf import build_ir_from_arch, parse_hf_config
    arch = parse_hf_config(dict(
        hidden_size=512, intermediate_size=1024, num_hidden_layers=2, num_attention_heads=8,
        vocab_size=8000), name="demo")
    monkeypatch.setattr(report, "load_config", lambda repo: (build_ir_from_arch(arch), arch))
    assert report.main(["--pdk", "asap7"]) == 0
    default = capsys.readouterr().out
    assert report.main(["--pdk", "asap7", "--cols-per-lane", "4", "--cell-um2", "0.0079"]) == 0
    shared = capsys.readouterr().out
    assert "Throughput" in default and "Throughput" not in shared
    assert "0.0079 um^2 from --cell-um2" in shared


def test_restricted_pack_format_is_stamped_on_the_report(tmp_path, monkeypatch, capsys):
    from ankhdjet.estimate.report import main as report_main
    from ankhdjet.pdks import discover_pdks, discover_precisions
    pack = tmp_path / "private"
    (pack / "estimators").mkdir(parents=True)
    (pack / "pack.yaml").write_text("name: private\ntiers: [estimate]\nrestricted: true\n")
    (pack / "precisions.yaml").write_text("- name: packed\n  bits: 3.5\n  lane_gates: 100\n")
    asap7 = (REPO_ROOT / "pdk/asap7/estimators/asap7.yaml").read_text()
    (pack / "estimators/asap7x.yaml").write_text(asap7.replace("name: asap7", "name: asap7x"))
    monkeypatch.setenv("ANKHDJET_PDK_PATH", str(pack))
    assert discover_precisions()["packed"].restricted
    assert discover_pdks()["asap7x"].restricted and not discover_pdks()["asap7"].restricted
    assert report_main(["--pdk", "asap7x", "--total-weights", "1e9", "--weight-bits", "4"]) == 0
    assert "restricted pack" in capsys.readouterr().out


def test_fit_runs_at_tiny_budget(capsys):
    assert fit_main(["--die-budget-mm2", "2"]) == 0
    out = capsys.readouterr().out
    assert "Die budget: 2.0 mm^2" in out
