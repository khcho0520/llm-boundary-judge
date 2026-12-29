"""시드별 K-means 배정·margin·후보 토픽(최근접 3개)을 덤프한다. LLM 호출 없음 (시드당 약 1분).
결과: runs/llm_reassign/candidates_s{seed}.json
실행: python scripts/dump_candidates.py --corpus-hash <hash> --seeds 42,43,44,45,46
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from config import RUNS_DIR  # noqa: E402
from llm_reassign import K, _kmeans, _umap_space, boundary_set, margins_and_candidates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-hash", required=True)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args()
    from core.data.corpus_store import load_corpus
    from core.data.prepare import get_corpus_embeddings
    from core.models import katr_model as km
    corpus = load_corpus(args.corpus_hash); emb = np.asarray(get_corpus_embeddings(corpus), dtype=np.float32)
    cfg = km.KATRConfig(n_topics=K)
    out = RUNS_DIR / "llm_reassign"; out.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in args.seeds.split(",")]:
        space = _umap_space(emb, seed, cfg)
        base, centers = _kmeans(space, seed)
        margin, cand = margins_and_candidates(space, centers, n_cand=3)
        assert np.all(cand[:, 0] == base)
        b10, thr10 = boundary_set(margin, 0.10); b15, thr15 = boundary_set(margin, 0.15)
        rec = {"seed": seed, "assignments": [int(a) for a in base], "margin": [float(m) for m in margin],
               "cand": [[int(c) for c in row] for row in cand], "boundary_q10": [int(i) for i in b10],
               "boundary_q15": [int(i) for i in b15], "thr_q10": thr10, "thr_q15": thr15}
        (out / f"candidates_s{seed}.json").write_text(json.dumps(rec))
        print(f"seed {seed}: boundary q10={len(b10)} q15={len(b15)} written")


if __name__ == "__main__":
    main()
