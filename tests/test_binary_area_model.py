"""Area-model coverage for QuantScheme.BINARY layers, mirroring the
ternary pins in test_area_model.py.

Both binary scale_axis variants are checked against the actual reference
RTL they estimate (docs/binary_and_matmulfree_investigation.md):
  - scale_axis="output" (requantize_affine.sv/cirom_act_total_beh.sv):
    reuses cirom_nor_tile exactly, plus one array-wide accumulator and a
    between-layer combine needing two constant multiplies instead of one.
  - scale_axis="input" (cirom_input_axis_affine_beh.sv): no popcount tree
    at all -- two shared multiplies, M per-column adders, and its own
    folded-in requantize.

Uses pytest asserts (not test_area_model.py's print-and-return-bool
helper, which pytest never fails on) so a regression here actually
fails the suite.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.package

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ankhdjet.backend.verilog import PipelineConfig
from ankhdjet.estimate.area_model import (
    PDK, ACC_GATES_PER_BIT, _multibit_precision, estimate_between, estimate_layer,
    estimate_pipeline,
)
from ankhdjet.frontend.ir import Layer, LayerType, ModelIR, QuantScheme, WeightTensor


def synthetic_pdk(**overrides) -> PDK:
    base = dict(
        name="synthetic", process_nm=130.0, node_scale=1.0,
        bitcell_um2=2.5, gate_equivalent_um2=10.0, transistors_per_gate=4,
        popcount_gates_per_row=64, between_layer_gates_per_channel=200,
        serializer_gates_per_row=20, sram_um2_per_bit=1.0,
        array_overhead_frac=0.0, die_routing_overhead_frac=0.0,
        clock_mhz=500.0, vdd_v=1.8, synth_calibration=1.0,
    )
    base.update(overrides)
    return PDK(**base)


def ternary_layer(n: int, m: int) -> Layer:
    rng = np.random.default_rng(0xB1)
    w = rng.choice([-1, 0, 1], size=(n, m)).astype(np.int8)
    return Layer(name="t", layer_type=LayerType.LINEAR, input_dim=n, output_dim=m,
                weights={"weight": WeightTensor(name="weight", data=w, scheme=QuantScheme.TERNARY)})


def output_axis_binary_layer(n: int, m: int) -> Layer:
    rng = np.random.default_rng(0xB2)
    w = rng.integers(0, 2, size=(n, m)).astype(np.int8)
    wt = WeightTensor(name="weight", data=w, scheme=QuantScheme.BINARY,
                      scale=np.ones((1, m)), bias=np.zeros((1, m)), scale_axis="output")
    return Layer(name="b_out", layer_type=LayerType.LINEAR, input_dim=n, output_dim=m,
                weights={"weight": wt})


def input_axis_binary_layer(n: int, m: int) -> Layer:
    rng = np.random.default_rng(0xB3)
    w = rng.integers(0, 2, size=(n, m)).astype(np.int8)
    wt = WeightTensor(name="weight", data=w, scheme=QuantScheme.BINARY,
                      scale=np.ones((n, 1)), bias=np.zeros((n, 1)), scale_axis="input")
    return Layer(name="b_in", layer_type=LayerType.LINEAR, input_dim=n, output_dim=m,
                weights={"weight": wt})


def test_default_plan_no_longer_requires_ternary():
    pdk = synthetic_pdk()
    # Used to raise ValueError("the default plan takes ternary weights");
    # binary's mask-programmed sign reuses the identical 1T, two-rail cell.
    estimate_layer(output_axis_binary_layer(32, 16), pdk)
    estimate_layer(input_axis_binary_layer(32, 16), pdk)


def test_output_axis_binary_reuses_ternary_array_plus_one_accumulator():
    n, m = 64, 32
    pdk = synthetic_pdk()
    rep_t = estimate_layer(ternary_layer(n, m), pdk)
    rep_b = estimate_layer(output_axis_binary_layer(n, m), pdk)

    assert rep_b.cells_um2 == pytest.approx(rep_t.cells_um2)
    assert rep_b.bitline_um2 == pytest.approx(rep_t.bitline_um2)
    assert rep_b.acc_bits == rep_t.acc_bits

    gate_um2 = pdk.gate_equivalent_um2 * pdk.synth_calibration
    expected_extra = ACC_GATES_PER_BIT * rep_t.acc_bits * gate_um2
    assert rep_b.lane_um2 - rep_t.lane_um2 == pytest.approx(expected_extra)


def test_binary_scheme_is_never_sparse():
    n, m = 32, 16
    pdk = synthetic_pdk()
    rep_out = estimate_layer(output_axis_binary_layer(n, m), pdk)
    rep_in = estimate_layer(input_axis_binary_layer(n, m), pdk)
    # A binary sign mask never floats a drain (0 routes BL-, not "off"),
    # unlike ternary's genuinely-sparse zero.
    assert rep_out.active_cells == n * m
    assert rep_in.active_cells == n * m


def test_input_axis_binary_has_no_popcount_tree():
    n, m = 64, 32
    pdk = synthetic_pdk()
    rep = estimate_layer(input_axis_binary_layer(n, m), pdk)

    assert rep.cells_um2 == pytest.approx(n * m * pdk.bitcell_um2)

    gate_um2 = pdk.gate_equivalent_um2 * pdk.synth_calibration
    scale_w, k_bits = 16, 8
    mult_gates = _multibit_precision().multiplier_gates
    shared_mult_um2 = 2 * mult_gates * scale_w * k_bits * gate_um2
    adder_um2 = (m + 1) * ACC_GATES_PER_BIT * rep.acc_bits * gate_um2
    combine_um2 = m * pdk.between_layer_gates_per_channel * gate_um2
    assert rep.popcount_um2 == pytest.approx(shared_mult_um2 + adder_um2 + combine_um2)


def test_estimate_between_affine_doubles_the_multiply_not_the_serializer():
    pdk = synthetic_pdk()
    plain = estimate_between(0, 32, pdk, include_serializer=True)
    affine = estimate_between(0, 32, pdk, include_serializer=True, affine=True)
    assert affine.requantize_um2 == pytest.approx(2 * plain.requantize_um2)
    assert affine.serializer_um2 == pytest.approx(plain.serializer_um2)


def test_input_axis_binary_cycles_one_row_per_cycle_not_bit_serial():
    # cirom_input_axis_affine_beh sweeps one row per cycle (N total),
    # independent of k_bits and not bounded by subcol_rows -- unlike the
    # bit-serial, subcol-bounded NOR-array convention every other layer
    # in this codebase uses.
    n, m = 300, 16
    pdk = synthetic_pdk()
    model = ModelIR(name="m", layers=[input_axis_binary_layer(n, m)])
    cfg = PipelineConfig(k_bits=8, subcol_rows=64, nor_array=True)
    r = estimate_pipeline(model, cfg, pdk)
    assert r.cycles_per_token == n


def test_input_axis_binary_has_no_separate_between_layer_stage():
    # emit_layer_input_axis_affine already folds its own per-column
    # requantize in -- a following between_layer stage would double-count.
    n, m = 32, 16
    pdk = synthetic_pdk()
    model = ModelIR(name="m", layers=[
        input_axis_binary_layer(n, m), input_axis_binary_layer(m, 8),
    ])
    cfg = PipelineConfig(k_bits=8, subcol_rows=64, nor_array=True)
    r = estimate_pipeline(model, cfg, pdk)
    assert len(r.between_reports) == 0
