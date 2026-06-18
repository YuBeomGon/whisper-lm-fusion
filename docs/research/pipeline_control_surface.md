# rewrite/best-phase3-013 Control Surface

이 문서는 `rewrite/best-phase3-013` 브랜치가 실제로 노출하는 sweep 가능한 노브를
정리한다. 이 브랜치는 실험 정책 enum을 확장하는 대신, 검증된
`best_transcribe_phase3_013` 디코딩 규칙을 고정하고 수치 knob만 바깥으로 둔다.

## 1. Core exposed knobs

| 축 | 옵션 | 기본 |
|---|---|---|
| search / N-best | `beam_size`, `num_hypotheses`, `patience` | `5`, `5`, `2.0` |
| CT2 generate | `length_penalty`, `repetition_penalty`, `no_repeat_ngram_size`, `max_length`, `sampling_topk`, `sampling_temperature` | CT2/best-compatible defaults |
| constraints | `suppress_blank`, `suppress_tokens`, `max_initial_timestamp_index`, `suppress_cjk_kana` | `True`, `(-1,)`, `50`, `True` |
| gates | `logprob_threshold`, `no_speech_threshold`, `compression_ratio_threshold` | `-1.0`, `0.6`, `2.4` |
| fallback climb | `temperature_fallback`, `fallback_sampling_topk` | `(0.2, 0.4, 0.6)`, `0` |
| language | `language`, `task`, `language_policy`, `language_override_prob` | `ko`, `transcribe`, `per_window_confident`, `0.7` |
| long-form seek | `window_seconds`, `timestamp_resolution`, `min_advance_seconds`, `silence_percentile` | `30.0`, `0.02`, `20.0`, `20.0` |
| context | `context_policy`, `max_context_tokens` | `confidence_gated`, `200` |
| align trim | `align_tail_trim`, `align_prob_floor`, `align_min_run`, trigger flags | `True`, `0.3`, `8`, `True` |
| fusion | `lm_enabled`, `alpha`, `topk`, `fusion_debug` | `False`, `None`, `None`, `False` |
| diagnostics | `return_segments`, `return_scores`, `return_nbest` | all `False` |

## 2. Fixed algorithms

The following algorithms are intentionally fixed in this branch:

- N-best selection: prefer non-degenerate candidates, then highest logprob.
- Fallback trigger: run only when the selected candidate is not confident+clean.
- Fallback pass: `beam_size=1`, `num_hypotheses=1`, configured temperature ladder.
- Language branch: fixed base language or confident single-language override.
- Context carry: only confident, non-degenerate windows seed the next prompt.

## 3. Example sweep groups

### Search / deletion resistance

```python
DecodeOptions(
    beam_size=5,
    num_hypotheses=5,
    patience=2.0,
    compression_ratio_threshold=2.4,
)
```

### Fallback climb

```python
DecodeOptions(
    temperature_fallback=(0.2, 0.4, 0.6),
    fallback_sampling_topk=0,
    logprob_threshold=-1.0,
    no_speech_threshold=0.6,
)
```

### Korean operational mask + context

```python
DecodeOptions(
    language="ko",
    language_policy="per_window_confident",
    language_override_prob=0.7,
    suppress_cjk_kana=True,
    context_policy="confidence_gated",
    max_context_tokens=200,
)
```

## 4. Not part of this branch's public surface

These remain research or other-branch concerns unless reintroduced in code and tests:

- `selection_policy`
- `fallback_policy`
- `dual_band`
- `no_speech_logprob_threshold`
- `context_policy="always"`
- token-MBR or longer-within-margin selector modes
