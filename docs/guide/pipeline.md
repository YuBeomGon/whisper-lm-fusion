# Pipeline — rewrite/best-phase3-013 decoding flow

이 문서는 `rewrite/best-phase3-013` 브랜치의 실제 `transcribe()` 흐름을 설명한다.
이 브랜치는 `selection_policy`, `fallback_policy`, `dual_band` 같은 실험 enum을
노출하지 않는다. 검증된 best decoder 규칙을 고정하고, 필요한 임계값과 CT2 generate
knob만 `DecodeOptions`로 노출한다.

- 전체 파라미터: [`parameters.md`](parameters.md)
- 정본 계약/경계: [`../SSOT.md`](../SSOT.md)
- fusion 운영: [`fusion.md`](fusion.md)

---

## 1. 전체 흐름

```
[전처리, 1회]
  · audio -> mono float32 vector
  · DecodeOptions merge + CJK/Kana suppress token cache
  · fusion kwargs resolve
  · frame RMS energy 계산

[윈도우 루프]
  1. decide_cut              RMS trough 기반 cut / hard window cut
  2. extract_features         backend-native feature 생성
  3. language decision        fixed 또는 confident detect_language override
  4. prompt build             SOT + optional <|startofprev|> context
  5. base generate            CT2 beam/N-best generate
  6. candidate normalize      text/logprob/no_speech/degenerate 계산
  7. fixed N-best select      clean 우선, 같은 class 안에서는 logprob 최대
  8. fallback climb           실패 window만 beam_size=1 temperature 재디코드
  9. optional align trim      저신뢰/degenerate tail trim
 10. output collect           text/segments/scores/nbest opt-in 기록
 11. context update           confident+clean window만 다음 prompt에 carry
 12. seek advance             silence cut 또는 마지막 timestamp 기반 전진

[종료]
  · window text를 공백으로 join해 TranscriptionResult 반환
```

---

## 2. 단계별 설명

### 2.1 Window cut

`window_seconds` 길이의 hard window를 기본으로 잡고, full window인 경우
`min_advance_seconds` 이후 구간에서 RMS가 `silence_percentile` floor 이하인 최저점을 찾는다.
찾으면 `silence_cut=True`로 그 지점에서 자르고, 못 찾으면 hard window 끝에서 자른다.

### 2.2 Timestamp mode

마지막 chunk이거나 silence cut이면 `<|notimestamps|>`를 붙여 clean text mode로 디코드한다.
full window를 hard cut한 경우에는 timestamp token을 허용하고, 마지막 timestamp를 다음 seek
전진량으로 사용한다.

### 2.3 Language policy

- `fixed`: 항상 `language` 토큰을 사용한다.
- `per_window_confident`: backend `detect_language()` 결과가 기본 언어와 다르고
  `language_override_prob` 이상일 때만 해당 언어로 바꾼다.

감지 결과가 없거나 확률이 낮으면 기본 `language`를 유지한다.

### 2.4 Prompt / context

Prompt는 `<|startoftranscript|><|lang|><|task|>`로 시작한다. `context_policy`가
`confidence_gated`이고 직전 window가 confident+clean이면 `<|startofprev|>` 뒤에 최근
`max_context_tokens`를 붙인다. `context_policy="off"`면 context를 붙이지 않는다.

### 2.5 N-best selection

CT2 `generate()`에서 받은 전체 N-best를 후보로 만든다. 후보마다 gzip compression ratio를
계산해 `compression_ratio_threshold`를 넘으면 degenerate로 본다.

선택 규칙은 고정이다.

1. 텍스트가 비어 있는 후보는 제외한다.
2. non-degenerate 후보가 하나라도 있으면 그 안에서 고른다.
3. non-degenerate 후보가 없으면 전체 후보에서 고른다.
4. 선택 pool 안에서는 `logprob`가 가장 높은 후보를 고른다.

### 2.6 Temperature fallback

선택 후보가 confident+clean이면 fallback을 하지 않는다. confident 조건은
`logprob >= logprob_threshold` 또는 `no_speech_prob >= no_speech_threshold`이고,
clean 조건은 non-degenerate다.

실패 window에서는 `temperature_fallback` 값을 순서대로 시도한다. 각 rung은
`beam_size=1`, `num_hypotheses=1`, `sampling_topk=fallback_sampling_topk`로 재디코드한다.
새 후보는 기존 후보 pool에 누적되고, 매번 같은 N-best 선택 규칙으로 다시 고른다.
해당 rung 자체가 confident+clean이면 climb을 멈춘다.

### 2.7 Align tail trim

`align_tail_trim=True`이고 선택 후보가 저신뢰 또는 degenerate이면 backend의
`align_tail_trim()` hook을 호출한다. CT2 backend는 align posterior에서 끝부분의
저확률 token run을 찾아 자른다. hook이 없거나 trim 조건을 만족하지 않으면 no-op이다.

### 2.8 Context update

다음 window로 context를 넘기는 조건도 고정이다.

- `context_policy="off"`: 항상 reset.
- `confidence_gated`: token이 있고, `logprob >= logprob_threshold`이며,
  non-degenerate일 때만 text token을 carry.
- 실패/degenerate window는 오류 전파를 막기 위해 context를 reset.

### 2.9 Output

`TranscriptionResult.text`는 항상 채워진다. 아래는 요청한 경우에만 채워진다.

- `return_segments=True`: window별 `Segment(text, start, end, logprob, no_speech_prob)`
- `return_scores=True`: 선택 후보의 window logprob 목록
- `return_nbest=True`: window별 후보 진단 dict 목록

---

## 3. 운영 팁

- byte-for-byte best decoder 비교가 필요하면 `suppress_cjk_kana=False`로 둔다.
- 빠른 발화에서 deletion/loop가 보이면 `beam_size`, `num_hypotheses`,
  `temperature_fallback`, `compression_ratio_threshold`를 sweep한다.
- CJK/Kana 튐이 문제인 한국어 운영에서는 기본 `suppress_cjk_kana=True`를 유지한다.
- 정책 enum 기반 실험(`selection_policy`, `fallback_policy`, `dual_band`)은 이 브랜치의
  public surface가 아니다.
