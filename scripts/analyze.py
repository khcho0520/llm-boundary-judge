"""Compute every number of the paper from the local run records.

Input  (not redistributed, produced by scripts/llm_reassign.py and scripts/classifiers.py):
  runs/llm_reassign/..., runs/classifiers/...  document-level assignments
  runs/labels.json                             {"l1": [...], "l2": [...]} category of each document
Output (aggregated values only, no document-level data):
  results/per_seed.json   per-seed values of every condition
  results/checks.json     candidate-order, abstention, 15% boundary, disagreement, coverage of the boundary sets
  results/bootstrap.json  95% intervals from 2,000 bootstrap resamples of documents

Boundary purity uses one topic -> majority-category mapping per seed, fixed on the K-means assignment of all documents.
Run: python scripts/analyze.py [--runs runs]
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 43, 44, 45, 46]
MAIN = ["kmeans", "centroid_2", "random_2", "llm_2", "centroid_3", "random_3", "llm_3"]
J35 = "judge_qwen4_35b_a3b/frozen"
JGPT = "judge_gpt_oss_20b/frozen/think_low"
REPS = 50


def load(p):
    return json.loads(Path(p).read_text())


def majority(base, lab):
    """topic -> majority category over all documents; ties go to the alphabetically first category."""
    out = {}
    for t in np.unique(base):
        c = Counter(lab[base == t].tolist()); c.pop(None, None)
        out[int(t)] = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default=str(ROOT / "runs")); args = ap.parse_args()
    RUNS = Path(args.runs); RB = RUNS / "llm_reassign"
    lab = load(RUNS / "labels.json"); L = {k: np.array(lab[k], dtype=object) for k in ("l1", "l2")}
    N = len(L["l1"])
    base, bidx, cand, maps = {}, {}, {}, {}
    for s in SEEDS:
        km = load(RB / f"kmeans_s{s}.json"); cd = load(RB / f"candidates_s{s}.json")
        assert km["assignments"] == cd["assignments"] and sorted(km["boundary_idx"]) == sorted(cd["boundary_q10"])
        base[s] = np.array(km["assignments"]); bidx[s] = np.array(km["boundary_idx"]); cand[s] = np.array(cd["cand"])
        maps[s] = {k: majority(base[s], L[k]) for k in L}

    def hit(a, s, level, idx=None):
        idx = bidx[s] if idx is None else idx
        return np.array([maps[s][level][int(a[i])] == L[level][i] for i in idx], dtype=float)

    def own_purity(a, level):
        m = majority(a, L[level]); return float(np.mean([m[int(t)] == x for t, x in zip(a, L[level])]))

    def rows(name, get, seeds=SEEDS, corpus=False):
        """get(seed) -> (assignment, extra)"""
        out = {}
        for s in seeds:
            a, extra = get(s); b = bidx[s]
            r = {"purity_4": float(hit(a, s, "l1").mean()), "purity_40": float(hit(a, s, "l2").mean()),
                 "changed_pct": float(np.mean(a[b] != base[s][b]) * 100), "n_boundary": int(len(b))}
            if corpus:
                r["corpus_purity_4"] = own_purity(a, "l1"); r["corpus_purity_40"] = own_purity(a, "l2")
            for k in ("parse_fail", "none_pick", "first_option_pick_rate", "consistent_all_orders_pct", "ties", "llm_minutes"):
                if k in extra: r[k] = extra[k]
            n = int(name.split("cand")[-1]) if "cand" in name else 0
            if n:
                ref = np.array(load(RB / f"centroid_{n}_s{s}.json")["assignments"]); r["agree_with_rule_pct"] = float(np.mean(a[b] == ref[b]) * 100)
            out[str(s)] = r
        return out

    def rec(sub, cond):
        def g(s):
            r = load(RB / sub / f"{cond}_s{s}.json"); return np.array(r["assignments"]), r["extra"]
        return g

    P = {}
    labels = {"kmeans": "K-means", "centroid": "Centroid", "random": "Random", "llm": "LLM"}
    for c in MAIN:
        k, _, n = c.partition("_"); P[labels[k] + (f" cand{n}" if n else "")] = rows(f"cand{n}" if n else "", rec("", c), corpus=True)

    # placebo matched to the change rate of the LLM, mean of 50 draws per seed
    for n in (2, 3):
        out = {}
        for s in SEEDS:
            b = bidx[s]; cs = cand[s][b, :n]; keep_p = 1 - load(RB / f"llm_{n}_s{s}.json")["extra"]["changed_pct_of_boundary"] / 100
            rng = np.random.default_rng(10_000 + s * 10 + n); v1, v2, ch = [], [], []
            for _ in range(REPS):
                a = base[s].copy(); keep = rng.random(len(b)) < keep_p; other = rng.integers(1, n, size=len(b))
                a[b] = np.where(keep, cs[:, 0], cs[np.arange(len(b)), other])
                v1.append(hit(a, s, "l1").mean()); v2.append(hit(a, s, "l2").mean()); ch.append(np.mean(~keep) * 100)
            out[str(s)] = {"purity_4": float(np.mean(v1)), "purity_40": float(np.mean(v2)), "changed_pct": float(np.mean(ch)), "n_boundary": int(len(b))}
        P[f"Matched cand{n}"] = out

    for name, sub in (("Qwen4-35B-A3B", J35), ("gpt-oss-20b", JGPT)):
        for n in (2, 3): P[f"{name} cand{n}"] = rows(f"cand{n}", rec(sub, f"llm_{n}"))
    P["Qwen4-35B-A3B vote cand2"] = rows("cand2", rec(J35, "llmvote_2"))
    P["Qwen4-35B-A3B vote cand3"] = rows("cand3", rec(J35, "llmvote_3"), [42])
    P["Qwen4-35B-A3B reasoning cand2"] = rows("cand2", rec(J35 + "/think_low", "llm_2"), [42])
    for n in (2, 3): P[f"Qwen3.5-27B cand{n}"] = rows(f"cand{n}", rec("judge_qwen3.5_27b", f"llm_{n}"), [42])
    # order and abstention checks of the main judge (topic material fixed to that of the main runs)
    for n in (2, 3): P[f"LLM current-first cand{n}"] = rows(f"cand{n}", rec("frozen", f"llm_{n}_fixed"))
    P["LLM none-option cand3"] = rows("cand3", rec("frozen", "llm_3_none"))

    # classifiers: log-probabilities over the 20 topics, restricted to the candidates
    for tag, name in (("lr", "Logistic regression"), ("roberta", "KLUE-RoBERTa-base")):
        for n in (2, 3, 20):
            def g(s, n=n, tag=tag):
                r = load(RUNS / "classifiers" / f"{tag}_s{s}.json"); lp = np.array(r["logp_boundary"]); b = np.array(r["boundary_idx"])
                assert (b == bidx[s]).all(); a = base[s].copy()
                if n == 20: a[b] = lp.argmax(1)
                else:
                    cs = cand[s][b, :n]; a[b] = cs[np.arange(len(b)), np.take_along_axis(lp, cs, 1).argmax(1)]
                return a, {}
            P[f"{name} " + (f"cand{n}" if n < 20 else "all topics")] = rows(f"cand{n}" if n < 20 else "", g)

    # stability: ARI between the assignments of two seeds, ten pairs
    A = {c: {s: np.array(load(RB / f"{c}_s{s}.json")["assignments"]) for s in SEEDS} for c in MAIN}
    stab = {c: {f"{a}-{b}": float(adjusted_rand_score(A[c][a], A[c][b])) for a, b in itertools.combinations(SEEDS, 2)} for c in MAIN}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/per_seed.json").write_text(json.dumps({"n_documents": N, "conditions": P, "stability_ari": stab}, indent=1, ensure_ascii=False))

    # ---- checks
    C = {}
    J = [len(set(bidx[a]) & set(bidx[b])) / len(set(bidx[a]) | set(bidx[b])) for a, b in itertools.combinations(SEEDS, 2)]
    C["boundary_sets"] = {"mean_jaccard": float(np.mean(J)), "union_documents": len(set().union(*[set(bidx[s].tolist()) for s in SEEDS]))}
    C["same_category_of_two_candidates_pct"] = {str(s): float(np.mean([maps[s]["l1"][int(x)] == maps[s]["l1"][int(y)] for x, y in cand[s][bidx[s], :2]]) * 100) for s in SEEDS}
    dis = {}
    for n in (2, 3):
        dis[f"cand{n}"] = {}
        for s in SEEDS:
            b = bidx[s]; l, r, k = A[f"llm_{n}"][s], A[f"centroid_{n}"][s], base[s]; d = b[l[b] != r[b]]
            keep = r[b] == k[b]
            dis[f"cand{n}"][str(s)] = {"disagree_pct": float(len(d) / len(b) * 100), "llm_purity_4": float(hit(l, s, "l1", d).mean()), "rule_purity_4": float(hit(r, s, "l1", d).mean()),
                                      "llm_keeps_when_rule_keeps_pct": float(np.mean(l[b][keep] == k[b][keep]) * 100), "llm_moves_when_rule_moves_pct": float(np.mean(l[b][~keep] != k[b][~keep]) * 100)}
    C["llm_against_rule"] = dis
    # reversal of the two candidates: random order against current-first order, both with the fixed topic material
    flip = {}
    for s in SEEDS:
        b = bidx[s]; rnd = np.array(load(RB / "frozen" / f"llm_2_s{s}.json")["assignments"]); fix = np.array(load(RB / "frozen" / f"llm_2_fixed_s{s}.json")["assignments"])
        rng = np.random.default_rng(s * 1000 + 2); rev = np.array([(rng.permutation(2) != np.arange(2)).any() for _ in b])
        same = rnd[b] == fix[b]; inc = b[rev & ~same]
        flip[str(s)] = {"n_reversed": int(rev.sum()), "same_topic_pct": float(same[rev].mean() * 100), "same_order_same_topic_pct": float(same[~rev].mean() * 100),
                        "inconsistent_purity_4": {"random_order": float(hit(rnd, s, "l1", inc).mean()), "current_first": float(hit(fix, s, "l1", inc).mean()), "kmeans": float(hit(base[s], s, "l1", inc).mean())}}
    C["order_reversal"] = flip
    # 15% boundary, seed 42
    q = {}
    k15 = load(RB / "q15/kmeans_s42.json"); b15 = np.array(k15["boundary_idx"]); assert (np.array(k15["assignments"]) == base[42]).all()
    for c in MAIN: q[c] = float(hit(np.array(load(RB / f"q15/{c}_s42.json")["assignments"]), 42, "l1", b15).mean())
    C["boundary_15pct_seed42"] = {"n_boundary": int(len(b15)), "purity_4": q}
    (ROOT / "results/checks.json").write_text(json.dumps(C, indent=1, ensure_ascii=False))

    # ---- document bootstrap (documents resampled over the union of the boundary sets)
    pairs = [("llm_2", "centroid_2"), ("llm_2", "random_2"), ("llm_3", "centroid_3"), ("llm_3", "random_3"), ("llm_2", "kmeans"), ("llm_3", "kmeans"), ("centroid_2", "kmeans"), ("centroid_3", "kmeans")]
    rng = np.random.default_rng(2026); B = {}
    for lv, nm in (("l1", "4"), ("l2", "40")):
        for a, b in pairs:
            d = pd.concat([pd.DataFrame({"doc": bidx[s], "d": hit(A[a][s], s, lv) - hit(A[b][s], s, lv)}) for s in SEEDS])
            g = d.groupby("doc").d.agg(["sum", "count"]); S, K = g["sum"].to_numpy(), g["count"].to_numpy(); bs = []
            for _ in range(2000):
                i = rng.integers(0, len(S), len(S)); bs.append(S[i].sum() / K[i].sum())
            B[f"{a} - {b} | {nm} classes"] = {"ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "n_documents": int(len(S))}
    (ROOT / "results/bootstrap.json").write_text(json.dumps(B, indent=1))
    print("written results/per_seed.json, checks.json, bootstrap.json")


if __name__ == "__main__":
    main()
