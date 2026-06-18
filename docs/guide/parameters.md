# Parameters — rewrite/best-phase3-013 reference

`load()`는 모델/백엔드/fusion 기본값을 한 번 정하고, `transcribe()` /
`DecodeOptions`는 요청마다 디코딩 동작을 바꾼다. 이 브랜치는 정책 enum을
확장하는 실험 브랜치가 아니라, 검증된 `best_transcribe_phase3_013` 동작을
고정된 control surface로 노출한다.

자세한 단계별 흐름은 [`pipeline.md`](pipeline.md), fusion 운영은
[`fusion.md`](fusion.md)를 따른다.

---

## 1. `load()` — init-time

```python
engine = whisper_lm_fusion.load(
    model_path,
    lm_path=None,
    *,
    backend="ct2",
    device="cuda",
    compute_type="float16",
    alpha_default=0.0,
    topk_default=50,
    fusion_mode="topk",
    processor_path=None,
    verify_lm_metadata=True,
    tokenizer_hash=None,
    ct2_model_hash=None,
)
```

| 인자 | 기본 | 설명 |
|---|---:|---|
| `model_path` | — | CT2 변환 Whisper 모델 경로 |
| `lm_path` | `None` | KenLM `.binary` 경로. `None`이면 fusion 불가 |
| `backend` | `"ct2"` | 실행 백엔드. 현재 기본 registry는 `ct2` |
| `device` / `compute_type` | `"cuda"` / `"float16"` | CT2 디바이스/정밀도 |
| `alpha_default` / `topk_default` | `0.0` / `50` | request에서 `alpha`/`topk`가 `None`일 때 쓰는 fusion 기본값 |
| `fusion_mode` | `"topk"` | artifact/호환성 라벨. 현재 generate kwargs에는 전달하지 않음 |
| `processor_path` | `None` | tokenizer/processor 경로. 미지정 시 `model_path` |
| `verify_lm_metadata` | `True` | `lm_path`가 있을 때 sidecar metadata 검증 |
| `tokenizer_hash` / `ct2_model_hash` | `None` | 현재 모델 해시. sidecar 값과 불일치하면 로드 거부 |

---

## 2. `DecodeOptions` — request-time

`engine.transcribe(audio, sr, **overrides)` 또는 `DecodeOptions(...)`로 전달한다.
기본값은 `best_transcribe_phase3_013`을 재현한다. 단, `suppress_cjk_kana=True`는
한국어 운영용으로 추가된 기본 script mask라서 byte-for-byte 재현이 필요하면
`False`로 둔다.

### 2.1 Language / task

| 파라미터 | 기본 | 설명 |
|---|---:|---|
| `language` | `"ko"` | 기본 SOT 언어 토큰 |
| `task` | `"transcribe"` | Whisper task 토큰 |
| `language_policy` | `"per_window_confident"` | `fixed` 또는 `per_window_confident` |
| `language_override_prob` | `0.7` | detect_language가 다른 언어를 이 확률 이상으로 감지할 때만 override |

### 2.2 Search / N-best

| 파라미터 | 기본 | 설명 |
|---|---:|---|
| `beam_size` | `5` | 1차 beam search 폭 |
| `num_hypotheses` | `5` | 반환받을 N-best 수. CT2 kwargs에서는 `beam_size` 이하로 clamp |
| `patience` | `2.0` | CT2 beam patience |
| `length_penalty` | `1.0` | 길이 보정 |
| `repetition_penalty` | `1.0` | 반복 억제. `1.0`이면 off |
| `no_repeat_ngram_size` | `0` | n-gram 반복 차단. `0`이면 off |
| `max_length` | `448` | 윈도우당 최대 생성 토큰 |
| `sampling_topk` | `1` | 1차 pass top-k. 기본은 deterministic |
| `sampling_temperature` | `0.0` | 1차 pass temperature |

### 2.3 Constraints / gates

| 파라미터 | 기본 | 설명 |
|---|---:|---|
| `suppress_blank` | `True` | 시작 blank 억제 |
| `suppress_tokens` | `(-1,)` | CT2/model default suppress set |
| `max_initial_timestamp_index` | `50` | 첫 timestamp 상한 |
| `logprob_threshold` | `-1.0` | 저신뢰 판단 기준 |
| `no_speech_threshold` | `0.6` | confidence gate에 쓰는 no-speech 기준 |
| `compression_ratio_threshold` | `2.4` | gzip 압축비 기반 degeneracy 기준 |
| `suppress_cjk_kana` | `True` | vocab scan으로 CJK/Kana 토큰을 추가 억제 |

### 2.4 Temperature fallback

| 파라미터 | 기본 | 설명 |
|---|---:|---|
| `temperature_fallback` | `(0.2, 0.4, 0.6)` | 첫 pass가 confident+clean이 아닐 때만 순차 재디코드. 빈 tuple이면 off |
| `fallback_sampling_topk` | `0` | fallback pass의 `sampling_topk`. `0`은 full distribution sampling |

Fallback pass는 `beam_size=1`, `num_hypotheses=1`로 실행되고, confident+clean rung을
만나면 즉시 멈춘다.

### 2.5 Segmentation / context / align

| 파라미터 | 기본 | 설명 |
|---|---:|---|
| `window_seconds` | `30.0` | long-form window 길이 |
| `timestamp_resolution` | `0.02` | timestamp token 및 RMS hop 해상도 |
| `min_advance_seconds` | `20.0` | silence cut 탐색/seek 최소 전진 가드 |
| `silence_percentile` | `20.0` | RMS silence floor percentile |
| `context_policy` | `"confidence_gated"` | `off` 또는 `confidence_gated` |
| `max_context_tokens` | `200` | 다음 window prompt에 붙일 최대 context 토큰 |
| `align_tail_trim` | `True` | 저신뢰/degenerate window에서 backend align hook으로 tail trim |
| `align_prob_floor` | `0.3` | align posterior tail 기준 |
| `align_min_run` | `8` | 연속 저posterior 최소 길이 |
| `align_trigger_low_logprob` / `align_trigger_degenerate` | `True` / `True` | align trim trigger |

### 2.6 Fusion

| 파라미터 | 기본 | 설명 |
|---|---:|---|
| `lm_enabled` | `False` | 요청 단위 fusion on/off |
| `alpha` | `None` | `None`이면 `alpha_default`, `<=0`이면 fusion kwargs 미전달 |
| `topk` | `None` | `None`이면 `topk_default` |
| `fusion_debug` | `False` | patched CT2 fusion debug flag |

### 2.7 Output opt-in

| 파라미터 | 기본 | 채워지는 필드 |
|---|---:|---|
| `return_segments` | `False` | `TranscriptionResult.segments` |
| `return_scores` | `False` | `TranscriptionResult.scores` |
| `return_nbest` | `False` | `TranscriptionResult.nbest` |
