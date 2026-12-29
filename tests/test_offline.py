"""Offline checks (no Ollama, no corpus): prompt, answer parsing, and the released results."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_reassign as lr  # noqa: E402

MAT = {"labels": {3: "설명 가", 7: "설명 나"}, "anchor_kps": {3: ["가1", "가2"], 7: ["나1"]}, "keywords": {}, "examples": {3: ["예시 1", "예시 2"], 7: ["예시 3"]}}


def test_prompt_and_parsing():
    prompt, letters = lr.build_prompt("제목", [7, 3], MAT, none_option=True)
    assert letters == ["A", "B", "C"] and prompt.index("설명 나") < prompt.index("설명 가") and "헤드라인: 제목" in prompt
    assert lr.parse_choice(" b.", letters) == 1 and lr.parse_choice("D", letters) is None and lr.parse_choice("", letters) is None


def test_margin_is_relative_gap():
    m, c = lr.margins_and_candidates(np.array([[1.0, 0.0]]), np.array([[0.0, 0.0], [5.0, 0.0], [11.0, 0.0]]))
    assert np.isclose(m[0], 0.75) and c[0].tolist() == [0, 1, 2]


def test_released_results_match_table_1():
    P = json.loads((ROOT / "results/per_seed.json").read_text())["conditions"]
    mean = lambda c, k: round(float(np.mean([r[k] for r in P[c].values()])), 3)
    assert [mean(c, "purity_4") for c in ("K-means", "Centroid cand2", "LLM cand2", "Centroid cand3", "LLM cand3")] == [0.647, 0.681, 0.662, 0.680, 0.636]
    assert [mean(c, "purity_40") for c in ("K-means", "Centroid cand2", "LLM cand2")] == [0.234, 0.274, 0.244]
