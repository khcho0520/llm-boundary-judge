"""재추론 점검: 시드 42 경계 문서 앞 N건의 llm_2 프롬프트를 캐시 없이 다시 보내 저장된 답과 비교한다.
실행: python scripts/check_reinference.py <hash> [N=120]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import llm_reassign as lr  # noqa: E402
from core.data.corpus_store import load_corpus  # noqa: E402
from core.llm.ollama_client import get_default_client  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
R = ROOT / "runs/llm_reassign"
corpus = load_corpus(sys.argv[1]); cd = json.loads((R / "candidates_s42.json").read_text()); raw = json.loads((R / "frozen_material/material_s42.json").read_text())
mat = {k: {int(t): v for t, v in raw[k].items()} for k in ("labels", "anchor_kps", "keywords", "examples")}
rng = np.random.default_rng(42 * 1000 + 2); llm = get_default_client(); same = []
for i in cd["boundary_q10"][:N]:
    cs = [int(c) for c in cd["cand"][i][:2]]; prompt, letters = lr.build_prompt(corpus.texts[i], [cs[k] for k in rng.permutation(2)], mat, False)
    ask = lambda cache: lr.parse_choice(llm.chat_text(lr.JUDGE_MODEL, [{"role": "user", "content": prompt}], temperature=0.0, max_tokens=8, use_cache=cache, cache_tag=lr.PROMPT_TAG), letters)
    same.append(ask(True) == ask(False))
print({"n_prompts": len(same), "same_answer_share": float(np.mean(same))})
