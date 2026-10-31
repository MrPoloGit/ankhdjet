"""The estimator figures in docs/results.md come from the estimator: the
coverage table's flagship row is recomputed from the checkpoint's config so
the published table cannot drift from the model."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from ankhdjet.estimate import report
from ankhdjet.frontend.hf import build_ir_from_arch, parse_hf_config

RESULTS = REPO_ROOT / "docs" / "results.md"
FLAGSHIP = "microsoft/bitnet-b1.58-2B-4T"
FLAGSHIP_CONFIG = dict(
    hidden_size=2560, intermediate_size=6912, num_hidden_layers=30,
    num_attention_heads=20, num_key_value_heads=5, vocab_size=128256,
    max_position_embeddings=4096,
)


def test_coverage_table_flagship_row_matches_the_estimator(monkeypatch, capsys):
    row = next(line for line in RESULTS.read_text().splitlines()
               if line.startswith(f"| {FLAGSHIP} |"))
    published = int(re.search(r"\| (\d+) \|$", row).group(1))
    arch = parse_hf_config(FLAGSHIP_CONFIG, name="flagship")
    monkeypatch.setattr(report, "load_config", lambda repo: (build_ir_from_arch(arch), arch))
    assert report.main(["--pdk", "asap7", "--repo-id", FLAGSHIP, "--subcol-rows", "256", "--kv-context", "4096"]) == 0
    total = float(re.search(r"TOTAL\s+:\s+([\d.]+) mm", capsys.readouterr().out).group(1))
    assert round(total) == published
