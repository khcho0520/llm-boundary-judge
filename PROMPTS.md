# Prompts

The prompts are in Korean. Braces mark the parts that are filled in. All calls use temperature 0.

## 1. Judgment, two candidates

*Choose which of the candidate topics below fits the news headline best. ... Answer with one letter only (A/B). Do not explain.*

```text
다음 뉴스 헤드라인이 아래 후보 주제 가운데 어느 것에 가장 잘 맞는지 고르세요.

헤드라인: {headline}

후보 주제:
A. {description of topic 1} (키프레이즈: {up to six keyphrases}; 예시: "{example headline 1}" / "{example headline 2}")
B. {description of topic 2} (키프레이즈: {up to six keyphrases}; 예시: "{example headline 1}" / "{example headline 2}")

답은 A/B 중 한 글자만 출력하세요. 설명은 쓰지 마세요.
```

With three candidates a third line `C.` is added and the last line reads `A/B/C`.

## 2. Judgment with the option to abstain, three candidates

*D. Fits none of the topics above.*

```text
다음 뉴스 헤드라인이 아래 후보 주제 가운데 어느 것에 가장 잘 맞는지 고르세요.

헤드라인: {headline}

후보 주제:
A. {description of topic 1} (키프레이즈: {up to six keyphrases}; 예시: "{example headline 1}" / "{example headline 2}")
B. {description of topic 2} (키프레이즈: {up to six keyphrases}; 예시: "{example headline 1}" / "{example headline 2}")
C. {description of topic 3} (키프레이즈: {up to six keyphrases}; 예시: "{example headline 1}" / "{example headline 2}")
D. 위 어느 주제에도 맞지 않음

답은 A/B/C/D 중 한 글자만 출력하세요. 설명은 쓰지 마세요.
```

Source: `build_prompt` in `scripts/llm_reassign.py`. The candidates are in random order except in the current-first check.

## 3. Keyphrases and topic descriptions

The keyphrase prompt is `_build_prompt` in `core/models/qualit/keyphrase.py`, and the prompt for the one-sentence topic description is `distill_theme` in `core/models/qualit/labeling.py`.
