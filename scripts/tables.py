"""Print Tables 1-3 and the numbers quoted in the text. Reads only results/*.json, so it runs without the corpus.

Run: python scripts/tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

R = Path(__file__).resolve().parents[1] / "results"
D = json.loads((R / "per_seed.json").read_text()); C = json.loads((R / "checks.json").read_text()); B = json.loads((R / "bootstrap.json").read_text())
P = D["conditions"]


def v(name, key): return np.array([r[key] for r in P[name].values()], dtype=float)


def test(x, y, delta=0.01):
    d = x - y; n = len(d); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return dict(mean=d.mean(), lo=d.mean() - t * se, hi=d.mean() + t * se, p=2 * stats.t.sf(abs(d.mean() / se), n - 1), dz=d.mean() / d.std(ddof=1),
                p_nonsup=stats.t.cdf((d.mean() - delta) / se, n - 1), below=int((d < 0).sum()), n=n)


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0.
    for k, i in enumerate(o): run = max(run, min(1., (len(ps) - k) * ps[i])); out[i] = run
    return out


print("Table 1. Conditions and results on the boundary documents")
stab = {"K-means": "kmeans", **{f"{a} cand{n}": f"{b}_{n}" for a, b in (("Centroid", "centroid"), ("Random", "random"), ("LLM", "llm")) for n in (2, 3)}}
for c in ["K-means"] + [f"{a} cand{n}" for n in (2, 3) for a in ("Centroid", "Random", "Matched", "LLM")]:
    x, y = v(c, "purity_4"), v(c, "purity_40"); s = f"{np.mean(list(D['stability_ari'][stab[c]].values())):.3f}" if c in stab else "-"
    print(f"  {c:16s} {x.mean():.3f} ({x.std(ddof=1):.3f})  {y.mean():.3f} ({y.std(ddof=1):.3f})  changed {v(c, 'changed_pct').mean():.1f}  stability {s}")

print("\nTable 2. Confirmatory comparisons (Holm over the eight tests)")
T = [(n, o, k, test(v(f"LLM cand{n}", f"purity_{k}"), v(f"{o} cand{n}", f"purity_{k}"))) for n in (2, 3) for o in ("Centroid", "Random") for k in (4, 40)]
for (n, o, k, t), ph in zip(T, holm([t["p"] for *_, t in T])):
    b = B[f"llm_{n} - {o.lower()}_{n} | {k} classes"]["ci95"]
    print(f"  LLM-{n} - {o}-{n} {k:2d}: {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] pHolm {ph:.3f} dz {t['dz']:+.2f} doc CI [{b[0]:+.3f}, {b[1]:+.3f}] p(d>=.01) {t['p_nonsup']:.4f}")

print("\nTable 3. Other judges and classifiers against the rule")
for c in P:
    if c.split(" cand")[0] in ("K-means", "Centroid", "Random", "Matched", "LLM"): continue
    n = c.split("cand")[-1] if "cand" in c else "3"; rule = f"Centroid cand{n}"
    if len(P[c]) < 5:
        r, q = P[c]["42"], P[rule]["42"]; print(f"  {c:32s} seed 42: {r['purity_4']:.3f} / {r['purity_40']:.3f} (rule {q['purity_4']:.3f} / {q['purity_40']:.3f})"); continue
    a, b = test(v(c, "purity_4"), v(rule, "purity_4")), test(v(c, "purity_40"), v(rule, "purity_40"))
    print(f"  {c:32s} {v(c, 'purity_4').mean():.3f} / {v(c, 'purity_40').mean():.3f}  4: {a['mean']:+.3f} [{a['lo']:+.3f}, {a['hi']:+.3f}]  40: {b['mean']:+.3f} [{b['lo']:+.3f}, {b['hi']:+.3f}]  below {a['below']} / {b['below']}  p(d>=.01) {a['p_nonsup']:.3f} / {b['p_nonsup']:.3f}")

print("\nNumbers in the text")
t = test(v("LLM cand2", "purity_4"), v("K-means", "purity_4")); print(f"  LLM-2 - K-means, 4 classes: {t['mean']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}]")
cp = {c: (v(c, "corpus_purity_4").mean(), v(c, "corpus_purity_40").mean()) for c in stab}
print("  whole-corpus purity range:", [f"{max(x[i] for x in cp.values()) - min(x[i] for x in cp.values()):.3f}" for i in (0, 1)])
for k in (4, 40):
    r = [(v(f"LLM cand{n}", f"purity_{k}") - v(f"{p} cand{n}", f"purity_{k}")).mean() / (v(f"Centroid cand{n}", f"purity_{k}") - v(f"{p} cand{n}", f"purity_{k}")).mean() for n in (2, 3) for p in ("Random", "Matched")]
    print(f"  advantage over the placebos as a share of that of the rule, {k} classes: {min(r)*100:.0f}% to {max(r)*100:.0f}%")
print("  unparsable answers (%):", {n: round(float((v(f'LLM cand{n}', 'parse_fail') / v(f'LLM cand{n}', 'n_boundary')).mean() * 100), 2) for n in (2, 3)})
S = D["stability_ari"]; print("  seed pairs in which the LLM is less stable than K-means:", {n: sum(S[f'llm_{n}'][p] < S['kmeans'][p] for p in S['kmeans']) for n in (2, 3)})
print("  boundary sets:", C["boundary_sets"], "| two candidates in the same category (%):", round(np.mean(list(C["same_category_of_two_candidates_pct"].values())), 1))
for n in (2, 3):
    d = C["llm_against_rule"][f"cand{n}"]; m = lambda k: np.array([x[k] for x in d.values()])
    print(f"  cand{n}: disagree {m('disagree_pct').mean():.1f}%, purity rule {m('rule_purity_4').mean():.3f} LLM {m('llm_purity_4').mean():.3f}; keeps|rule keeps {m('llm_keeps_when_rule_keeps_pct').min():.1f}-{m('llm_keeps_when_rule_keeps_pct').max():.1f}; moves|rule moves {m('llm_moves_when_rule_moves_pct').min():.1f}-{m('llm_moves_when_rule_moves_pct').max():.1f}")
f = C["order_reversal"].values(); print(f"  reversed order, same topic: {np.mean([x['same_topic_pct'] for x in f]):.1f}%; inconsistent judgments:", {k: round(float(np.average([x['inconsistent_purity_4'][k] for x in f], weights=[x['n_reversed'] * (100 - x['same_topic_pct']) for x in f])) * 100, 1) for k in ("random_order", "current_first", "kmeans")})
print(f"  none option chosen: {(v('LLM none-option cand3', 'none_pick') / v('LLM none-option cand3', 'n_boundary')).mean()*100:.1f}%"); print("  15% boundary (seed 42):", C["boundary_15pct_seed42"])
for c in P:
    if "cand" in c and "agree_with_rule_pct" in P[c]["42"]: print(f"  {c:32s} changed {v(c, 'changed_pct').min():.1f}-{v(c, 'changed_pct').max():.1f} (mean {v(c, 'changed_pct').mean():.1f}); agrees with the rule {v(c, 'agree_with_rule_pct').min():.1f}-{v(c, 'agree_with_rule_pct').max():.1f} (mean {v(c, 'agree_with_rule_pct').mean():.1f})")
    if "llm_minutes" in next(iter(P[c].values())): print(f"      {c}: seconds per document {np.round(v(c, 'llm_minutes') * 60 / v(c, 'n_boundary'), 2).tolist()}")
