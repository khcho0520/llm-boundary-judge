"""경계 문서의 LLM 직접 재배정 실험.

가설: KATR 앵커(LLM 판단을 임베딩 평균 벡터로 압축)는 배정을 개선하지 못했지만,
LLM이 경계 문서를 *직접 읽고* 후보 토픽 중 하나를 고르면 배정이 좋아질 수 있다.

절차 (시드별):
  1. K-means 배정(KATR 1단계 = BERTopic-KMeans, 앞선 연구의 기준 배정)을 기준(base)으로 둔다.
  2. 배정 공간(UMAP 5차원)에서 각 문서의 1위·2위 중심 거리 여유(margin = (d2 - d1) / d2)를 구하고,
     하위 q(기본 10%)를 경계 문서로 정의한다. 후보 토픽 = 최근접 중심 n개(2 또는 3).
  3. 토픽 설명 재료: KATR 4단계와 동일(앵커 키프레이즈 + c-TF-IDF 코어 키워드 + LLM 한 문장 설명)을
     K-means 배정 위에서 만든다 (LLM 캐시 재사용).
  4. 경계 문서에 대해 조건별 재배정:
       kmeans        기준: 변경 없음
       centroid_n    규칙 대조군: 원 임베딩 공간에서 후보 n개 중 최근접 중심
       random_n      위약 대조군: 후보 n개 중 무작위 (시드 고정)
       llm_n         LLM 판정: 헤드라인 + 후보 n개(설명·키프레이즈·예시 헤드라인) → 한 글자 선택, 후보 순서 무작위
       llm_n_fixed   순서 편향 측정: 현재 토픽을 항상 첫 번째로 제시
       llm_n_none    "어느 것도 아님" 선택지 추가 → 선택 시 현재 유지
  5. 평가: 논문과 같은 지표(evaluate) + 4대분류/40세부분류 대비 경계 문서 부분집합 purity,
     변경 비율, 위치 편향(첫 번째 선택 비율), 파싱 실패율. 시드 간 안정성 ARI는 --summarize 에서 계산.
  6. --export-gold N: 골드 라벨링용 CSV(경계 문서 N건, 후보 무작위 순서) 출력.
     --score-gold FILE: 사람이 채운 CSV로 조건별 골드 일치율 계산.

실행 순서와 명령은 scripts/run_all.sh 참고 (Ollama 실행 중이어야 한다).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import DEFAULT_LLM_MODEL, RUNS_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("llm_reassign")

OUT = RUNS_DIR / "llm_reassign"
OUT.mkdir(parents=True, exist_ok=True)
THINK = False          # --think: False | low | medium | high (추론 모드 판정)
JUDGE_MAX_TOKENS = 8   # --judge-max-tokens: 추론 모드에서는 크게 (예: 2048)
MATERIAL_DIR = None   # --material-dir: 토픽 설명 재료를 파일에서 고정 로드 (재생성하지 않음)
JUDGE_MODEL = DEFAULT_LLM_MODEL   # --judge-model 로 교체 (토픽 설명 재료는 항상 DEFAULT_LLM_MODEL 로 생성)


def set_judge_model(name, quantile=0.10):
    """판정 모델·경계 비율이 기본값과 다르면 결과를 하위 폴더에 따로 저장한다
    (judge_<model>/, q<pct>/, judge_<model>/q<pct>/)."""
    global JUDGE_MODEL, OUT
    JUDGE_MODEL = name
    OUT = RUNS_DIR / "llm_reassign"
    if name != DEFAULT_LLM_MODEL:
        OUT = OUT / ("judge_" + re.sub(r"[^A-Za-z0-9.]+", "_", name))
    if abs(quantile - 0.10) > 1e-9:
        OUT = OUT / f"q{int(round(quantile * 100)):02d}"
    if MATERIAL_DIR is not None:
        OUT = OUT / "frozen"
    if THINK is not False:
        OUT = OUT / f"think_{THINK}"
    OUT.mkdir(parents=True, exist_ok=True)
K = 20
TOP = 10
LETTERS = "ABCDEFGH"
MAIN_CONDITIONS = ["kmeans", "centroid_2", "random_2", "llm_2", "centroid_3", "random_3", "llm_3"]
BIAS_CONDITIONS = ["llm_2_fixed", "llm_3_fixed", "llm_3_none"]
PROMPT_TAG = "reassign_v1"


# ====================================================================== helpers
def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def _ari(a, b):
    from sklearn.metrics import adjusted_rand_score
    a = np.asarray(a); b = np.asarray(b); m = (a >= 0) & (b >= 0)
    return float(adjusted_rand_score(a[m], b[m]))


def _purity(assignments, labels, idx=None):
    """토픽별 다수 레이블 비율. idx가 주어지면 그 부분집합의 문서만 (토픽 다수 레이블은 전체로 결정)."""
    from collections import Counter
    a = np.asarray(assignments); lab = np.asarray(labels, dtype=object)
    ok = np.array([l is not None for l in lab])
    maj = {}
    for t in set(int(x) for x in a[ok]):
        maj[t] = Counter(lab[ok & (a == t)]).most_common(1)[0][0]
    sel = ok if idx is None else (ok & np.isin(np.arange(len(a)), idx))
    if not sel.any():
        return float("nan")
    return float(np.mean([maj[int(t)] == l for t, l in zip(a[sel], lab[sel])]))


def _labels(corpus):
    """(4대분류, 40세부분류) 문서별 레이블. 없으면 None."""
    from core.metrics.external import extract_major_category
    l1, l2 = [], []
    for d in corpus.docs:
        raw = str(d.meta.get("category") or "")
        first = raw.split("|")[0].strip()
        l1.append(extract_major_category(raw) or None)
        l2.append(first or None)
    return l1, l2


def _umap_space(emb, seed, cfg):
    from umap import UMAP
    n = len(emb)
    reducer = UMAP(n_neighbors=min(cfg.umap_n_neighbors, max(2, n - 1)),
                   n_components=min(cfg.umap_n_components, max(2, n - 2)),
                   min_dist=0.0, metric="cosine", random_state=seed)
    return np.asarray(reducer.fit_transform(emb), dtype=np.float32)


def _kmeans(space, seed, k=K):
    from sklearn.cluster import KMeans
    kk = max(2, min(int(k), len(space) - 1))
    km = KMeans(n_clusters=kk, random_state=seed, n_init=10).fit(space)
    return km.labels_.astype(int), km.cluster_centers_.astype(np.float32)


def margins_and_candidates(space, centers, n_cand=3):
    """배정 공간에서 각 문서의 중심 거리 순위. 반환: margin(n,), cand(n, n_cand) — cand[:,0]은 현재 토픽."""
    d = np.sqrt(((space[:, None, :] - centers[None, :, :]) ** 2).sum(-1))  # (n, K)
    order = np.argsort(d, axis=1)
    d1 = d[np.arange(len(d)), order[:, 0]]
    d2 = d[np.arange(len(d)), order[:, 1]]
    margin = (d2 - d1) / np.maximum(d2, 1e-9)
    return margin, order[:, :n_cand]


def boundary_set(margin, quantile):
    thr = float(np.quantile(margin, quantile))
    return np.where(margin <= thr)[0], thr


# ====================================================================== topic material (KATR step 2 + 4 on K-means)
def topic_material(corpus, emb, emb_norm, assignments, seed):
    """앵커 키프레이즈 + 코어 c-TF-IDF 키워드 + LLM 한 문장 설명 + 대표 헤드라인 2건."""
    from core.models import katr_model as km
    from core.models.qualit import labeling
    sys.path.insert(0, str(ROOT / "scripts"))
    from topic_material import _build_anchors_mode, _katr_finish

    cfg = km.KATRConfig(n_topics=K, keyword_core_fraction=0.5)
    model = km.KATRModel(cfg)
    anchors, anchor_kps, n_llm, stats = _build_anchors_mode(model, corpus, emb, emb_norm, assignments, cfg, "nearest", seed)
    keywords, labels = _katr_finish(model, corpus, emb, emb_norm, assignments, anchor_kps, cfg, core_fraction=0.5)
    examples = {}
    for tid in sorted(set(int(a) for a in assignments)):
        member = np.where(assignments == tid)[0]
        c = _normalize(emb[member].mean(axis=0, keepdims=True))
        sims = (emb_norm[member] @ c.T).ravel()
        examples[tid] = [corpus.texts[int(member[i])] for i in np.argsort(-sims)[:2]]
    return {"anchors": anchors, "anchor_kps": anchor_kps, "keywords": keywords, "labels": labels,
            "examples": examples, "n_llm_docs": int(n_llm), "filter_stats": stats}



def frozen_cache_check(corpus, seed, bidx, cand, mat):
    """고정 재료로 만든 본실험(llm_2, llm_3) 프롬프트가 9B 캐시에 있는지 확인 (LLM 호출 없음).
    전부 있으면 재료가 본실험과 같다는 뜻이다."""
    from core.llm.ollama_client import get_default_client
    from core.utils.hashing import stable_hash
    from core.llm import ollama_client as oc
    llm = get_default_client()
    for n_cand in (2, 3):
        rng = np.random.default_rng(seed * 1000 + n_cand); hit = 0
        for i in bidx:
            cs = [int(c) for c in cand[i][:n_cand]]
            order = [cs[k] for k in rng.permutation(len(cs))]
            prompt, _ = build_prompt(corpus.texts[i], order, mat, False)
            key = "chat:" + stable_hash({"v": oc.PROMPT_VERSION, "model": DEFAULT_LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                                         "temperature": 0.0, "max_tokens": 8, "tag": PROMPT_TAG}, length=32)
            hit += llm.cache.get(key) is not None
        log.info("seed %d: frozen-material cache check llm_%d: %d/%d prompts found (%.1f%%)", seed, n_cand, hit, len(bidx), hit / len(bidx) * 100)

# ====================================================================== LLM judge
def build_prompt(headline: str, cands: List[int], mat: dict, none_option: bool) -> Tuple[str, List[str]]:
    lines = ["다음 뉴스 헤드라인이 아래 후보 주제 가운데 어느 것에 가장 잘 맞는지 고르세요.", "",
             f"헤드라인: {headline}", "", "후보 주제:"]
    letters = []
    for i, tid in enumerate(cands):
        L = LETTERS[i]; letters.append(L)
        kps = ", ".join((mat["anchor_kps"].get(tid) or [])[:6] or (mat["keywords"].get(tid) or [])[:6])
        ex = " / ".join(f"\"{e[:60]}\"" for e in mat["examples"].get(tid, [])[:2])
        lines.append(f"{L}. {mat['labels'].get(tid, '')} (키프레이즈: {kps}; 예시: {ex})")
    if none_option:
        L = LETTERS[len(cands)]; letters.append(L)
        lines.append(f"{L}. 위 어느 주제에도 맞지 않음")
    lines += ["", f"답은 {'/'.join(letters)} 중 한 글자만 출력하세요. 설명은 쓰지 마세요."]
    return "\n".join(lines), letters


def parse_choice(text: str, letters: List[str]) -> Optional[int]:
    m = re.search(r"(?<![A-Za-z])([A-H])(?![A-Za-z])", (text or "").strip().upper())
    if not m or m.group(1) not in letters:
        return None
    return letters.index(m.group(1))


def judge_call(llm, prompt, temperature):
    """기본(추론 끔, 8토큰)은 본실험과 같은 클라이언트·캐시 경로. 추론 모드나 토큰 상한이 다르면 별도 요청·별도 캐시 키."""
    if THINK is False and JUDGE_MAX_TOKENS == 8:
        return llm.chat_text(JUDGE_MODEL, [{"role": "user", "content": prompt}], temperature=temperature,
                             max_tokens=8, use_cache=True, cache_tag=PROMPT_TAG)
    import requests
    from core.utils.hashing import stable_hash
    key = "chat:" + stable_hash({"v": "think1", "model": JUDGE_MODEL, "prompt": prompt, "temperature": temperature,
                                 "max_tokens": JUDGE_MAX_TOKENS, "think": THINK, "tag": PROMPT_TAG}, length=32)
    cached = llm.cache.get(key)
    if cached is not None:
        return str(cached)
    payload = {"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": THINK,
               "options": {"temperature": temperature, "num_predict": JUDGE_MAX_TOKENS, "num_ctx": 16384}}
    r = requests.post("http://localhost:11434/api/chat", json=payload, timeout=(10, 1800)); r.raise_for_status()
    text = str(((r.json().get("message") or {}).get("content")) or "").strip()
    if text:
        llm.cache.set(key, text)
    return text


def llm_choose(llm, headline, cands, mat, none_option, temperature):
    prompt, letters = build_prompt(headline, cands, mat, none_option)
    text = judge_call(llm, prompt, temperature)
    return parse_choice(text, letters), text


# ====================================================================== conditions
def run_condition(cond, corpus, emb_norm, base, bidx, cand, mat, seed, temperature):
    """경계 문서 bidx 에 대해 조건 cond 로 재배정. 반환: (assignments, extra)."""
    n_cand = int(cond.split("_")[1]) if "_" in cond else 0
    assign = base.copy()
    rng = np.random.default_rng(seed * 1000 + n_cand)
    extra = {"n_boundary": int(len(bidx)), "n_cand": n_cand}
    if cond == "kmeans":
        return assign, extra
    kind = cond.split("_")[0]
    variant = cond.split("_")[2] if cond.count("_") == 2 else ""
    if kind == "llmvote":
        return run_vote(cond, corpus, base, bidx, cand, mat, n_cand, temperature, extra, assign)
    centroids = {t: _normalize(emb_norm[base == t].mean(axis=0, keepdims=True))[0] for t in set(int(a) for a in base)}
    changed = first_pick = parse_fail = none_pick = 0
    llm = None
    if kind == "llm":
        from core.llm.ollama_client import get_default_client
        llm = get_default_client()
    t0 = time.perf_counter()
    for j, i in enumerate(bidx):
        cs = [int(c) for c in cand[i][:n_cand]]          # cs[0] = 현재 토픽
        if kind == "centroid":
            sims = [float(emb_norm[i] @ centroids[c]) for c in cs]
            new = cs[int(np.argmax(sims))]
        elif kind == "random":
            new = cs[int(rng.integers(len(cs)))]
        else:
            order = cs if variant == "fixed" else [cs[k] for k in rng.permutation(len(cs))]
            try:
                pick, _ = llm_choose(llm, corpus.texts[i], order, mat, none_option=(variant == "none"), temperature=temperature)
            except Exception as e:  # Ollama 실패 등: 현재 배정 유지, 파싱 실패로 집계
                log.warning("LLM call failed for doc %d: %s", i, e); pick = None
            if pick is None:
                parse_fail += 1; new = base[i]
            elif pick >= len(order):
                none_pick += 1; new = base[i]
            else:
                new = order[pick]
                first_pick += int(pick == 0)
            if j % 500 == 0 and j:
                log.info("  %s s%d: %d/%d boundary docs (%.1f min)", cond, seed, j, len(bidx), (time.perf_counter() - t0) / 60)
        if new != base[i]:
            changed += 1
        assign[i] = new
    extra.update({"changed": changed, "changed_pct_of_boundary": changed / max(1, len(bidx)) * 100,
                  "changed_pct_of_corpus": changed / len(base) * 100})
    if kind == "llm":
        extra.update({"parse_fail": parse_fail, "none_pick": none_pick,
                      "first_option_pick_rate": first_pick / max(1, len(bidx) - parse_fail - none_pick),
                      "llm_minutes": (time.perf_counter() - t0) / 60})
    return assign, extra


def run_vote(cond, corpus, base, bidx, cand, mat, n_cand, temperature, extra, assign):
    """순서 교차 다수결: 후보의 모든 순서(2개면 2가지, 3개면 6가지)로 판정한 뒤 최다 득표 토픽을 고른다.
    동률이면 현재 토픽을 유지한다. 순서와 무관하게 같은 토픽을 고른 문서 비율(일관성)도 기록한다."""
    from core.llm.ollama_client import get_default_client
    llm = get_default_client(); t0 = time.perf_counter()
    changed = consistent = parse_fail = first = calls = ties = 0
    for j, i in enumerate(bidx):
        cs = [int(c) for c in cand[i][:n_cand]]
        votes = []
        for order in itertools.permutations(cs):
            try:
                pick, _ = llm_choose(llm, corpus.texts[i], list(order), mat, none_option=False, temperature=temperature)
            except Exception as e:
                log.warning("LLM call failed for doc %d: %s", i, e); pick = None
            calls += 1
            if pick is None or pick >= len(order):
                parse_fail += 1; continue
            votes.append(order[pick]); first += int(pick == 0)
        if votes:
            cnt = {t: votes.count(t) for t in set(votes)}; top = max(cnt.values()); win = [t for t, c in cnt.items() if c == top]
            consistent += int(len(cnt) == 1)
            if len(win) > 1:
                ties += 1; new = base[i] if base[i] in win else base[i]
            else:
                new = win[0]
        else:
            new = base[i]
        changed += int(new != base[i]); assign[i] = new
        if j % 500 == 0 and j:
            log.info("  %s: %d/%d boundary docs (%.1f min)", cond, j, len(bidx), (time.perf_counter() - t0) / 60)
    extra.update({"changed": changed, "changed_pct_of_boundary": changed / max(1, len(bidx)) * 100,
                  "changed_pct_of_corpus": changed / len(base) * 100, "parse_fail": parse_fail, "none_pick": 0,
                  "first_option_pick_rate": first / max(1, calls - parse_fail), "n_calls": calls,
                  "consistent_all_orders_pct": consistent / max(1, len(bidx)) * 100, "ties": ties,
                  "llm_minutes": (time.perf_counter() - t0) / 60})
    return assign, extra


def record(cond, seed, corpus, emb, assign, base, bidx, mat, l1, l2, extra):
    from core.metrics.suite import evaluate
    from core.types import TopicResult
    res = TopicResult(model_name=cond, config_hash=cond, seed=seed, assignments=np.asarray(assign, dtype=int),
                      topic_keywords=mat["keywords"], topic_labels=mat["labels"])
    rep = evaluate(res, corpus, emb)
    m = {k: float(v) for k, v in rep.scalars.items()}
    m.update({"purity_l2": _purity(assign, l2), "purity_boundary_l1": _purity(assign, l1, bidx),
              "purity_boundary_l2": _purity(assign, l2, bidx), "ari_vs_kmeans": _ari(assign, base)})
    try:
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        ok = np.array([x is not None for x in l2])
        m["nmi_l2"] = float(normalized_mutual_info_score(np.asarray(l2, dtype=object)[ok].astype(str), np.asarray(assign)[ok]))
        m["ari_l2"] = float(adjusted_rand_score(np.asarray(l2, dtype=object)[ok].astype(str), np.asarray(assign)[ok]))
    except Exception:
        pass
    extra = {**extra, "judge_model": JUDGE_MODEL}
    rec = {"name": cond, "seed": seed, "metrics": m, "extra": extra,
           "topics": {str(t): {"label": mat["labels"].get(t, ""), "keywords": (mat["keywords"].get(t) or [])[:TOP],
                               "size": int(np.sum(np.asarray(assign) == t))} for t in sorted(set(int(a) for a in assign))},
           "boundary_idx": [int(i) for i in bidx], "assignments": [int(a) for a in assign]}
    (OUT / f"{cond}_s{seed}.json").write_text(json.dumps(rec, ensure_ascii=False))
    log.info("%-14s s%d: nmi=%.3f ari=%.3f pur=%.3f pur_l2=%.3f | boundary pur_l1=%.3f pur_l2=%.3f | changed=%.1f%% of boundary%s",
             cond, seed, m.get("nmi", 0), m.get("ari", 0), m.get("purity", 0), m.get("purity_l2", 0),
             m.get("purity_boundary_l1", 0), m.get("purity_boundary_l2", 0), extra.get("changed_pct_of_boundary", 0),
             f" | first-option {extra['first_option_pick_rate']:.2f} parse-fail {extra['parse_fail']}" if "first_option_pick_rate" in extra else "")
    return rec


# ====================================================================== per-seed driver
def run_seed(corpus, emb, seed, conditions, quantile, temperature, export_gold=0):
    from core.models import katr_model as km
    emb = np.asarray(emb, dtype=np.float32); emb_norm = _normalize(emb)
    cfg = km.KATRConfig(n_topics=K)
    t0 = time.perf_counter()
    cfile = RUNS_DIR / "llm_reassign" / f"candidates_s{seed}.json"
    if MATERIAL_DIR is not None and cfile.exists():
        # 고정 재료 모드: UMAP을 다시 계산하지 않고 본실험의 K-means 배정·margin·후보를 그대로 쓴다
        # (UMAP 재계산은 실행 환경에 따라 다른 투영을 낼 수 있어, 재료의 토픽 번호와 어긋날 수 있다)
        cd = json.loads(cfile.read_text())
        base = np.asarray(cd["assignments"], dtype=int); margin = np.asarray(cd["margin"], dtype=float); cand = np.asarray(cd["cand"], dtype=int)
        key = "boundary_q10" if abs(quantile - 0.10) < 1e-9 else ("boundary_q15" if abs(quantile - 0.15) < 1e-9 else None)
        if key is None:
            bidx, thr = boundary_set(margin, quantile)
        else:
            bidx = np.asarray(cd[key], dtype=int); thr = float(cd["thr_q10" if key == "boundary_q10" else "thr_q15"])
        log.info("seed %d: base assignment, margins and candidates loaded from %s", seed, cfile.name)
    else:
        space = _umap_space(emb, seed, cfg)
        base, centers = _kmeans(space, seed)
        margin, cand = margins_and_candidates(space, centers, n_cand=3)
        bidx, thr = boundary_set(margin, quantile)
    assert np.all(cand[:, 0] == base), "K-means 배정과 최근접 중심이 다릅니다"
    log.info("seed %d: K-means done (%.1f min); boundary q=%.2f → %d docs (margin ≤ %.4f)",
             seed, (time.perf_counter() - t0) / 60, quantile, len(bidx), thr)
    if MATERIAL_DIR is not None:
        raw = json.loads((Path(MATERIAL_DIR) / f"material_s{seed}.json").read_text())
        mat = {k: {int(t): v for t, v in raw[k].items()} for k in ("labels", "anchor_kps", "keywords", "examples")}
        mat.update({"n_llm_docs": raw.get("n_llm_docs", 0), "filter_stats": raw.get("filter_stats", {})})
        log.info("seed %d: topic material loaded (frozen) from %s", seed, MATERIAL_DIR)
        frozen_cache_check(corpus, seed, bidx, cand, mat)
    else:
        mat = topic_material(corpus, emb, emb_norm, base, seed)
    l1, l2 = _labels(corpus)
    (OUT / f"material_s{seed}.json").write_text(json.dumps(
        {"seed": seed, "quantile": quantile, "margin_threshold": thr, "n_boundary": int(len(bidx)),
         "margin_summary": {"mean": float(margin.mean()), "q10": float(np.quantile(margin, .1)), "q50": float(np.quantile(margin, .5))},
         "labels": {str(t): v for t, v in mat["labels"].items()},
         "anchor_kps": {str(t): v for t, v in mat["anchor_kps"].items()},
         "keywords": {str(t): v for t, v in mat["keywords"].items()},
         "examples": {str(t): v for t, v in mat["examples"].items()},
         "n_llm_docs": mat["n_llm_docs"], "filter_stats": mat["filter_stats"]}, ensure_ascii=False, indent=1))
    if export_gold:
        export_gold_csv(corpus, seed, bidx, cand, mat, export_gold)
        return
    for cond in conditions:
        if (OUT / f"{cond}_s{seed}.json").exists():
            log.info("%s s%d exists — skip", cond, seed); continue
        assign, extra = run_condition(cond, corpus, emb_norm, base, bidx, cand, mat, seed, temperature)
        record(cond, seed, corpus, emb, assign, base, bidx, mat, l1, l2, extra)


# ====================================================================== gold labelling
def export_gold_csv(corpus, seed, bidx, cand, mat, n):
    rng = np.random.default_rng(seed)
    pick = rng.choice(bidx, size=min(n, len(bidx)), replace=False)
    path = OUT / f"gold_sample_s{seed}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["doc_index", "headline", "option_A", "option_B", "option_C", "topic_A", "topic_B", "topic_C",
                    "annotator_choice (A/B/C/N)", "note"])
        for i in pick:
            cs = [int(c) for c in cand[i][:3]]
            order = [cs[k] for k in rng.permutation(3)]
            desc = [f"{mat['labels'].get(t, '')} | {', '.join((mat['anchor_kps'].get(t) or [])[:6])}" for t in order]
            w.writerow([int(i), corpus.texts[int(i)], *desc, *order, "", ""])
    log.info("gold sample written → %s (%d docs). 평가자는 A/B/C 또는 N(어느 것도 아님)을 기입.", path, len(pick))


def score_gold(path):
    rows = list(csv.DictReader(Path(path).open(encoding="utf-8-sig")))
    gold = {}
    for r in rows:
        c = (r.get("annotator_choice (A/B/C/N)") or "").strip().upper()
        if c in ("A", "B", "C"):
            gold[int(r["doc_index"])] = int(r[f"topic_{c}"])
    if not gold:
        print("no gold labels found"); return
    seed = int(re.search(r"_s(\d+)", Path(path).stem).group(1))
    print(f"gold labels: {len(gold)} docs (seed {seed})")
    for f in sorted(OUT.glob(f"*_s{seed}.json")):
        if f.name.startswith("material") or f.name.startswith("gold"):
            continue
        rec = json.loads(f.read_text())
        a = rec["assignments"]
        acc = np.mean([a[i] == t for i, t in gold.items()])
        print(f"  {rec['name']:<14} agreement with gold = {acc:.3f}")


# ====================================================================== summary
def summarize():
    import pandas as pd
    from scipy import stats
    recs = [json.loads(f.read_text()) for f in sorted(OUT.glob("*_s*.json")) if not f.name.startswith(("material", "gold"))]
    if not recs:
        print("no results"); return
    keys = ["nmi", "ari", "purity", "nmi_l2", "ari_l2", "purity_l2", "purity_boundary_l1", "purity_boundary_l2",
            "coherence_emb", "npmi", "ari_vs_kmeans"]
    df = pd.DataFrame([{"cond": r["name"], "seed": r["seed"], **{k: r["metrics"].get(k) for k in keys},
                        "changed_pct": r["extra"].get("changed_pct_of_boundary"),
                        "first_opt": r["extra"].get("first_option_pick_rate"), "parse_fail": r["extra"].get("parse_fail"),
                        "none_pick": r["extra"].get("none_pick")} for r in recs])
    lines = ["# LLM reassignment of boundary documents — summary", "",
             df.groupby("cond").agg(["mean", "std", "count"]).round(3).to_markdown(), ""]
    by = {}
    for r in recs:
        by.setdefault(r["name"], {})[r["seed"]] = np.array(r["assignments"])
    lines.append("## Stability ARI across seeds")
    for cond, d in by.items():
        if len(d) > 1:
            vals = [_ari(x, y) for x, y in itertools.combinations(d.values(), 2)]
            lines.append(f"- {cond}: {np.mean(vals):.3f} (SD {np.std(vals, ddof=1):.3f}, {len(vals)} pairs)")
    lines += ["", "## Paired t-tests vs kmeans (same seeds)"]
    base = df[df.cond == "kmeans"].set_index("seed")
    for cond in sorted(df.cond.unique()):
        if cond == "kmeans":
            continue
        sub = df[df.cond == cond].set_index("seed")
        common = sorted(set(sub.index) & set(base.index))
        if len(common) < 2:
            continue
        parts = []
        for k in ["nmi", "ari", "purity", "purity_l2", "purity_boundary_l1", "purity_boundary_l2"]:
            d = (sub.loc[common, k] - base.loc[common, k]).astype(float)
            t, p = stats.ttest_rel(sub.loc[common, k].astype(float), base.loc[common, k].astype(float))
            parts.append(f"{k} Δ={d.mean():+.4f} p={p:.3f}")
        lines.append(f"- {cond} (n={len(common)}): " + "; ".join(parts))
    out = ROOT / "results" / "llm_reassign_summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print(f"\nwritten → {out}")



# ====================================================================== setup check
def setup_check(corpus_hash):
    """실험 전 점검: Ollama·모델, 코퍼스·임베딩, 논문 실험 함수, LLM 판정 1회."""
    ok = True
    from core.llm.ollama_client import get_default_client
    llm = get_default_client()
    try:
        ver = llm.ping(); models = llm.list_models()
        print(f"[1] Ollama: {'OK ' + str(ver) if ver else 'FAIL'}; models: {len(models)}")
        for need in {DEFAULT_LLM_MODEL, JUDGE_MODEL}:
            if need not in models and not any(m.startswith(need) for m in models):
                print(f"    !! 모델 {need} 이 없습니다: ollama pull {need}"); ok = False
    except Exception as e:
        print(f"[1] Ollama FAIL: {e}"); ok = False
    try:
        from core.data.corpus_store import load_corpus
        from core.data.prepare import get_corpus_embeddings
        corpus = load_corpus(corpus_hash); emb = get_corpus_embeddings(corpus)
        l1, l2 = _labels(corpus)
        print(f"[2] corpus {corpus.name}: {len(corpus)} docs, emb {tuple(emb.shape)}, tokenized={'yes' if corpus.tokenized else 'NO'}, "
              f"labels l1={sum(x is not None for x in l1)} l2 classes={len(set(x for x in l2 if x))}")
    except Exception as e:
        print(f"[2] corpus/embeddings FAIL: {e}"); ok = False; corpus = None
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from topic_material import _build_anchors_mode, _katr_finish  # noqa: F401
        import umap, sklearn, scipy, pandas  # noqa: F401
        print("[3] topic_material 함수·umap·sklearn·scipy·pandas import OK")
    except Exception as e:
        print(f"[3] import FAIL: {e}"); ok = False
    if corpus is not None:
        mat = {"labels": {0: "반도체 수출과 산업 정책", 1: "프로야구 경기 결과"}, "anchor_kps": {0: ["반도체", "수출"], 1: ["프로야구", "승리"]},
               "keywords": {}, "examples": {0: ["삼성전자 반도체 수출 증가"], 1: ["LG 트윈스 5연승"]}}
        try:
            t0 = time.perf_counter()
            pick, text = llm_choose(llm, "SK하이닉스, HBM 수출 역대 최대", [0, 1], mat, False, 0.0)
            print(f"[4] LLM 판정 1회: 응답={text!r} → 선택 {pick} ({time.perf_counter() - t0:.1f}s; 기대값 0)")
            if pick != 0: print("    !! 기대와 다른 선택 — 프롬프트/모델을 확인하세요")
        except Exception as e:
            print(f"[4] LLM 판정 FAIL: {e}"); ok = False
    print("SETUP OK — 실험을 시작해도 됩니다." if ok else "SETUP 문제 있음 — 위 항목을 먼저 해결하세요.")


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-hash", required=True)
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--conditions", default="main", help="main | bias | all | 쉼표 목록")
    ap.add_argument("--quantile", type=float, default=0.10, help="경계 문서 비율 (margin 하위)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--export-gold", type=int, default=0)
    ap.add_argument("--score-gold", default="")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--check", action="store_true", help="실험 전 환경 점검만 수행")
    ap.add_argument("--judge-model", default=DEFAULT_LLM_MODEL, help="판정 LLM (예: qwen3.5:32b); 결과는 별도 폴더에 저장")
    ap.add_argument("--think", default="false", help="판정 추론 모드: false | low | medium | high")
    ap.add_argument("--judge-max-tokens", type=int, default=8, help="판정 출력 토큰 상한 (추론 모드는 2048 등)")
    ap.add_argument("--material-dir", default="", help="토픽 설명 재료(material_s{seed}.json) 폴더: 지정하면 재생성하지 않고 고정 사용, 결과는 frozen/ 하위 폴더")
    args = ap.parse_args()
    global MATERIAL_DIR, THINK, JUDGE_MAX_TOKENS
    if args.material_dir:
        MATERIAL_DIR = args.material_dir
    THINK = False if args.think in ("", "false", "False") else args.think
    JUDGE_MAX_TOKENS = args.judge_max_tokens
    set_judge_model(args.judge_model, args.quantile)
    if args.check:
        setup_check(args.corpus_hash); return
    if args.summarize:
        summarize(); return
    if args.score_gold:
        score_gold(args.score_gold); return
    from core.data.corpus_store import load_corpus
    from core.data.prepare import get_corpus_embeddings
    corpus = load_corpus(args.corpus_hash)
    emb = get_corpus_embeddings(corpus)
    conds = {"main": MAIN_CONDITIONS, "bias": BIAS_CONDITIONS, "all": MAIN_CONDITIONS + BIAS_CONDITIONS}.get(
        args.conditions, args.conditions.split(","))
    seeds = [int(s) for s in args.seeds.split(",")]
    log.info("corpus %s: %d docs; seeds %s; conditions %s; quantile %.2f; judge model %s → %s", corpus.name, len(corpus), seeds, conds, args.quantile, JUDGE_MODEL, OUT)
    t_all = time.perf_counter()
    for s in seeds:
        try:
            run_seed(corpus, emb, s, conds, args.quantile, args.temperature, export_gold=args.export_gold)
        except Exception:
            log.exception("seed %d failed — continuing", s)
    log.info("all done in %.1f h", (time.perf_counter() - t_all) / 3600)
    if not args.export_gold:
        summarize()


if __name__ == "__main__":
    main()
