"""LLM 없는 두 번째 대조군: 비경계 문서와 K-means 토픽 번호로 분류기를 학습해 경계 문서를 배정한다
(로지스틱 회귀(임베딩), KLUE-RoBERTa-base 미세조정). 결과: runs/classifiers/
실행: python scripts/classifiers.py <hash> [lr,roberta]
"""
from __future__ import annotations
import json, logging, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RUNS_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("classifiers")
OUT = RUNS_DIR / "classifiers"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44, 45, 46]
RB = RUNS_DIR / "llm_reassign"


def norm(m):
    m = np.asarray(m, dtype=np.float32); return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False)); log.info("saved %s", name)


def train_lr(Xtr, ytr, Xte, seed):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed).fit(Xtr, ytr)
    return clf, clf.predict_log_proba(Xte)


def train_roberta(texts_tr, ytr, texts_te, n_labels, seed, epochs=2, bs=32, lr=3e-5, max_len=64):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    name = "klue/roberta-base"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=n_labels).to(dev)
    enc = tok(list(texts_tr), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    y = torch.tensor(np.asarray(ytr), dtype=torch.long)
    n = len(y); steps = epochs * ((n + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    g = torch.Generator().manual_seed(seed); model.train(); t0 = time.perf_counter(); k = 0
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for b in range(0, n, bs):
            ix = perm[b:b + bs]
            out = model(input_ids=enc["input_ids"][ix].to(dev), attention_mask=enc["attention_mask"][ix].to(dev), labels=y[ix].to(dev))
            out.loss.backward(); opt.step(); sch.step(); opt.zero_grad(); k += 1
            if k % 200 == 0:
                log.info("    roberta step %d/%d loss %.3f (%.1f min)", k, steps, float(out.loss), (time.perf_counter() - t0) / 60)
    model.eval(); te = tok(list(texts_te), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    logits = []
    with torch.no_grad():
        for b in range(0, len(texts_te), 256):
            o = model(input_ids=te["input_ids"][b:b + 256].to(dev), attention_mask=te["attention_mask"][b:b + 256].to(dev))
            logits.append(torch.log_softmax(o.logits.float(), -1).cpu().numpy())
    return np.concatenate(logits), (time.perf_counter() - t0) / 60


def b_classifiers(corpus, emb, which):
    E = norm(emb); texts = corpus.texts; n = len(texts)
    for s in SEEDS:
        f = OUT / f"{which}_s{s}.json"
        if f.exists(): continue
        cd = json.loads((RB / f"candidates_s{s}.json").read_text())
        base = np.asarray(cd["assignments"], dtype=int); bidx = np.asarray(cd["boundary_q10"], dtype=int)
        isb = np.zeros(n, bool); isb[bidx] = True
        rest = np.where(~isb)[0]; rng = np.random.default_rng(s)
        val = np.sort(rng.choice(rest, int(0.05 * len(rest)), replace=False)); tr = np.setdiff1d(rest, val)
        te = np.concatenate([bidx, val]); t0 = time.perf_counter()
        if which == "lr":
            _, lp = train_lr(E[tr], base[tr], E[te], s); minutes = (time.perf_counter() - t0) / 60
        else:
            lp, minutes = train_roberta([texts[i] for i in tr], base[tr], [texts[i] for i in te], 20, s)
        lb, lv = lp[:len(bidx)], lp[len(bidx):]
        val_acc = float(np.mean(np.argmax(lv, 1) == base[val]))
        save(f.name, {"seed": s, "clf": which, "n_train": int(len(tr)), "n_val": int(len(val)), "val_acc": val_acc,
                      "minutes": minutes, "boundary_idx": [int(i) for i in bidx],
                      "logp_boundary": np.round(lb, 4).tolist()})
        log.info("B %s s%d: val acc %.3f, %.1f min", which, s, val_acc, minutes)


def main():
    from core.data.corpus_store import load_corpus
    from core.data.prepare import get_corpus_embeddings
    corpus = load_corpus(sys.argv[1]); emb = np.asarray(get_corpus_embeddings(corpus), dtype=np.float32)
    steps = {"lr": lambda: b_classifiers(corpus, emb, "lr"), "roberta": lambda: b_classifiers(corpus, emb, "roberta")}
    for st in (sys.argv[2].split(",") if len(sys.argv) > 2 else list(steps)):
        t0 = time.perf_counter(); log.info("=== step %s", st); steps[st](); log.info("=== step %s done (%.1f min)", st, (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()
