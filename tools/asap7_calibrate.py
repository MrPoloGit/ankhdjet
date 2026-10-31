"""Measure the CiROM macro's digital periphery on ASAP7 standard cells with yosys, the
area constants the estimator's gate counts are fitted to: the sampler and shared
accumulators of the digital controller, the grid controller's per-output
accumulation, the per-channel requantizer, and the plain blocks of
tools/asap7_calibrate_blocks.sv (accumulate lanes, multiply-accumulate lanes, the row
decoder, the column mux).

    uv run python tools/asap7_calibrate.py --lib-dir <ASAP7 NLDM liberty dir> --out build/asap7_cal/asap7_cal.json

The liberty files are the RVT/TT NLDM libraries of the ORFS asap7 platform. Areas
are in um^2 and in NAND2xp33 equivalents (0.05832 um^2), the gate-equivalent unit
that carries across nodes. ABC maps onto the simple and buffer cells (it fails
on the full ASAP7 set), so the areas lean slightly high against a flow that also
uses the AO/OA cells.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RTL = REPO / "rtl"
BLOCKS = Path(__file__).with_name("asap7_calibrate_blocks.sv")
LIBS = ("asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib", "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
        "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib")
NAND2_UM2 = 0.05832


def synth(run_dir: Path, top: str, params: dict, sources: list[Path], lib_dir: Path) -> dict:
    """One yosys run of `top` with `params`, mapped onto the ASAP7 cells: area and flop count."""
    run_dir.mkdir(parents=True, exist_ok=True)
    libs = [str((lib_dir / f).resolve()) for f in LIBS]
    seq = libs[-1]
    pset = " ".join(f"-set {k} {v}" for k, v in params.items())
    reads = "; ".join(f"read_liberty -lib {l}" for l in libs)
    flags = " ".join(f"-liberty {l}" for l in libs)
    files = " ".join(str(s) for s in sources)
    script = (f"{reads}; read_verilog -sv -defer {files}; chparam {pset} {top}; hierarchy -top {top}; "
              f"synth -top {top} -flatten; dfflibmap -liberty {seq}; abc {flags}; opt_clean; tee -q -o stat.txt stat {flags}")
    t0 = time.time()
    r = subprocess.run(["yosys", "-q", "-p", script], cwd=run_dir, capture_output=True, text=True, timeout=14400)
    (run_dir / "log.txt").write_text(r.stdout + r.stderr)
    stat = (run_dir / "stat.txt").read_text() if (run_dir / "stat.txt").exists() else ""
    m = re.search(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", stat)
    area = float(m.group(1)) if m else 0.0
    ff = sum(int(n) for n, c in re.findall(r"^\s+(\d+)\s+[\d.]*\s*((?:DFF|DHL|DLL|ASYNC)\S*)", stat, re.M))
    return {"rc": 0 if area else (r.returncode or 1), "seconds": round(time.time() - t0, 1),
            "area_um2": area, "ge": round(area / NAND2_UM2), "ff": ff, "top": top, "params": params}


def jobs(acc_w: int, act_w: int) -> list:
    """(tag, top, params, sources): the controller over columns and accumulators, the grid
    controller over its outputs, the requantizer, the plain lanes over their widths, the
    row decoder over its rows, the column mux over its inputs"""
    out = []
    ctrl = [RTL / "tt_digital" / "cirom_dig_ctrl.sv"]
    # the controller at its designed 4-bit activations; at least two passes (one pass sizes its group index to zero bits)
    for cols, acc in ((32, 8), (64, 8), (128, 8), (64, 16), (64, 32), (128, 64)):
        out.append((f"dig_ctrl_C{cols}_A{acc}", "cirom_dig_ctrl",
                    dict(N_ROWS=64, N_COLS=cols, N_ACC=acc, ACC_W=acc_w, ACT_W=4, STORE_ACTS=0), ctrl))
    grid = [RTL / "grid" / "cirom_grid_ctrl.sv"]
    for gc, mc in ((2, 16), (4, 16), (4, 32)):
        out.append((f"grid_ctrl_C{gc}x{mc}", "cirom_grid_ctrl",
                    dict(GRID_R=2, GRID_C=gc, MR=64, MC=mc, ACT_W=act_w, ACC_W=acc_w), grid))
    req = [RTL / "between_layer" / "requantize.sv"]
    for wacc in (acc_w, acc_w + 4):
        # a per-tensor scale that is not a power of two: the constant multiply is real logic
        out.append((f"requantize_W{wacc}", "requantize", dict(WACC=wacc, K=act_w, SCALE_W=16, Q_FRAC=8, SCALE_Q="16'h5A3B"), req))
    for acc in (16, 20, 24, 28, 32):
        out.append((f"ternary_lane_A{acc}", "cal_ternary_lane", dict(ACT_W=act_w, ACC_W=acc), [BLOCKS]))
    for w, a, acc in ((2, 8, 23), (3, 8, 24), (4, 4, 21), (4, 8, 25), (6, 8, 27), (8, 8, 29), (8, 4, 25)):
        out.append((f"mac_lane_W{w}_A{a}", "cal_mac_lane", dict(WEIGHT_W=w, ACT_W=a, ACC_W=acc), [BLOCKS]))
    for rows in (64, 256, 1024):
        out.append((f"row_decoder_R{rows}", "cal_row_decoder", dict(ROWS=rows), [BLOCKS]))
    for m in (4, 16, 32):
        out.append((f"column_mux_M{m}", "cal_column_mux", dict(M=m), [BLOCKS]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--out", default=str(REPO / "build" / "asap7_cal" / "asap7_cal.json"))
    ap.add_argument("--acc-w", type=int, default=20, help="accumulator width (a 1024-row ternary column at 8-bit activations)")
    ap.add_argument("--act-w", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args(argv)
    out = Path(args.out); work = out.parent / "runs"
    todo = jobs(args.acc_w, args.act_w)

    def run(job):
        tag, top, params, sources = job
        res = synth(work / tag, top, params, sources, Path(args.lib_dir))
        print(f"{tag:24s} rc={res['rc']} area={res['area_um2']:9.1f}um2 ge={res['ge']:7d} ff={res['ff']:5d} {res['seconds']}s", flush=True)
        return tag, res

    with ThreadPoolExecutor(args.jobs) as ex:
        results = dict(ex.map(run, todo))
    out.write_text(json.dumps({"lib": "asap7sc7p5t RVT TT NLDM", "nand2_um2": NAND2_UM2, "acc_w": args.acc_w,
                               "act_w": args.act_w, "runs": results}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
