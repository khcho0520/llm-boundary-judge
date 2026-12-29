# LLM judgment of boundary documents in embedding-based topic modeling

Code, prompts, and result files for a controlled test on Korean news headlines. The paper is not published yet; the citation will be added here.

Documents that lie between two K-means clusters are the least certain part of a topic assignment. In this experiment an LLM reads each boundary document with a short description of its two or three candidate topics and picks one. The result is compared with a rule that needs no LLM (nearest topic centroid in the embedding space), with two random placebos, and with two supervised classifiers, on five seeds.

## Contents

| Path | Content |
|---|---|
| `PROMPTS.md` | The judgment prompts |
| `scripts/run_all.sh` | All commands of the experiment, in order |
| `scripts/llm_reassign.py` | K-means base, boundary set, topic descriptions, and all judgment conditions |
| `scripts/dump_candidates.py` | Stores the margins and the candidate topics of each seed |
| `scripts/classifiers.py` | Logistic regression and KLUE-RoBERTa-base trained on the non-boundary documents |
| `scripts/check_reinference.py` | Sends 120 stored prompts again and compares the answers |
| `scripts/analyze.py` | Local run records to `results/` (matched placebo, purity, stability, bootstrap) |
| `scripts/tables.py` | `results/` to Tables 1-3 and the numbers in the text |
| `core/` | Embedding, tokenization, Ollama client, keyphrase and description modules, metrics |

## Results

To print the tables of the paper from the released files, without the corpus or an LLM:

```bash
python scripts/tables.py
```

- `results/per_seed.json`: for every condition and seed, purity of the boundary documents on the 4 and the 40 categories, share of changed documents, agreement with the rule, unparsed answers, and time; ARI between the ten seed pairs.
- `results/checks.json`: overlap of the boundary sets, disagreement between the LLM and the rule, reversed candidate order, 15% boundary.
- `results/bootstrap.json`: 95% intervals from 2,000 bootstrap resamples of documents.
- `results/topics/`: size, description, keyphrases, and keywords of the K-means topics.
- `results/reinference_check.json`: result of the repeated prompts.

Names in the files: `Centroid` is the rule, `Random` the uniform placebo, `Matched` the placebo with the change rate of the LLM, `LLM` the Qwen3.5-9B judge, and `cand2`/`cand3` the number of candidates. `LLM current-first` always shows the current topic first. `vote` is a vote over all orders of the candidates. Conditions with one seed were run on seed 42 only.

## Data

The corpus is 60,363 headlines from five national daily newspapers, January 1 to March 31, 2026, in four top-level categories (politics, society, economy, international). The headlines come from BigKinds (Korea Press Foundation, https://www.bigkinds.or.kr) and are not redistributed here. The repository holds no headline texts, no document-level assignments, and no document-level category labels. Some topic names and keyphrases written by the models repeat a headline or a part of it; any text that shares ten or more consecutive characters with a headline of the corpus is replaced by `[withheld: overlaps a headline]`.

To run the experiment on your own BigKinds export (Excel or CSV with the title and `통합 분류1` columns), use `scripts/prepare_corpus.py`. `data/samples/sample_bigkinds.csv` is a synthetic file with made-up headlines that only shows the expected columns.

## Setup

Tested on macOS (Apple M4 Pro, 64 GB) with Python 3.11. All models run locally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

ollama pull bge-m3:latest
ollama pull qwen3.5:9b
ollama pull qwen4:35b-a3b
ollama pull gpt-oss:20b
ollama pull qwen3.5:27b
```

## Running the experiment

```bash
python scripts/prepare_corpus.py my_bigkinds_export.xlsx    # prints the corpus hash
bash scripts/run_all.sh <corpus hash>
python -m pytest tests -q                                   # offline tests
```

The topic descriptions of the main runs are copied to `runs/llm_reassign/frozen_material/` and used by all later runs, so every judge reads the same candidate descriptions. The later runs also read the stored K-means assignment and do not compute UMAP again.

## Notes

- Code comments and log messages are in Korean.
- Answers of the models are stored in `cache/llm_cache.sqlite`, so a prompt is not sent twice. Times per document are therefore too low in runs that repeat stored prompts (for example gpt-oss-20b, three candidates, seed 45, and the order checks).
- UMAP can give another projection on another machine, and quantized local models can give other answers. The files in `results/` are the values used in the paper.

## Related repository

The earlier study on the same corpus is at https://github.com/khcho0520/katr-topic. The modules in `core/` come from that repository.

## License

MIT License. See `LICENSE`.
