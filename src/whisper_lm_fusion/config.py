"""Configuration schemas for whisper-lm-fusion.

Two scopes, deliberately separated (see docs/implementation_plan.md §4):

- ``LoadConfig``   : init-time, set once in ``load()`` (model, device, fusion defaults).
- ``DecodeOptions``: request-time, passed to ``transcribe()`` (search, gates, segmentation).

``DecodeOptions`` is the **sweep surface**.  Its defaults reproduce the verified
self-evolve best decoder (``best_transcribe_phase3_013``) exactly; every CT2
``Whisper.generate`` knob is exposed so a sweep can vary it without editing engine
code.  The one deliberate addition on top of the best decoder is
``suppress_cjk_kana`` (Chinese/Japanese script masking).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Only the two language branches the best decoder actually uses.
LanguagePolicy = Literal["fixed", "per_window_confident"]
# Best resets context unless the window is confident+clean; "off" disables carry.
ContextPolicy = Literal["off", "confidence_gated"]


@dataclass(frozen=True)
class LoadConfig:
    """Init-time configuration. Set once when the engine boots."""

    model_path: Path
    backend: str = "ct2"  # selects the execution provider (see whisper_lm_fusion.backends)
    lm_path: Path | None = None  # patched-CT2 KenLM .binary; None => fusion unavailable
    device: str = "cuda"
    compute_type: str = "float16"

    # processor / tokenizer
    processor_path: str | Path | None = None  # defaults to model_path when None
    processor_local_files_only: bool = True

    # fusion defaults (a request may override these)
    alpha_default: float = 0.0
    topk_default: int = 50
    fusion_mode: str = "topk"

    # metadata gate: refuse LM load on tokenizer/model hash mismatch (design.md §3)
    verify_metadata: bool = True


@dataclass(frozen=True)
class FusionOptions:
    """Resolved per-request fusion settings handed to patched CT2.

    Note: ``lm_fusion_beta`` is intentionally absent — the patched binding does not
    expose it and it must not be passed (design.md §7).
    """

    enabled: bool = False
    model_path: Path | None = None
    alpha: float = 0.0
    asr_topk: int = 50
    debug: bool = False

    def to_generate_kwargs(self) -> dict[str, object]:
        if not self.enabled or self.model_path is None or self.alpha <= 0.0:
            return {}
        return {
            "lm_fusion_model_path": str(self.model_path),
            "lm_fusion_alpha": self.alpha,
            "lm_fusion_asr_topk": self.asr_topk,
            "lm_fusion_debug": self.debug,
        }


@dataclass(frozen=True)
class DecodeOptions:
    """Request-time decoding options — the sweep surface.

    Defaults reproduce ``best_transcribe_phase3_013`` exactly (set
    ``suppress_cjk_kana=False`` for byte-for-byte equivalence; it is the one
    behavior added on top of the best decoder).  The full CT2 ``Whisper.generate``
    parameter set is exposed so a sweep runner can turn every knob without
    touching engine code.
    """

    # language / task
    language: str = "ko"  # base prompt token: <|ko|>
    task: str = "transcribe"

    # --- CT2 Whisper.generate surface (full) ------------------------------
    # Defaults match the best decoder's first pass / CT2 generate defaults, so
    # leaving them untouched reproduces the best decoder.  All are sweepable.
    beam_size: int = 5
    num_hypotheses: int = 5  # N-best width returned by generate (read whole beam)
    patience: float = 2.0
    length_penalty: float = 1.0
    repetition_penalty: float = 1.0  # >1 penalizes repeats (anti-loop/hallucination)
    no_repeat_ngram_size: int = 0  # 0 = disabled
    max_length: int = 448  # max generated tokens per window
    sampling_topk: int = 1  # 1 = greedy within beam; >1 / 0 enable sampling
    sampling_topp: float = 1.0  # nucleus sampling cutoff (1.0 = off)
    sampling_temperature: float = 0.0  # first-pass temperature (greedy with topk=1)
    suppress_blank: bool = True
    suppress_tokens: tuple[int, ...] = (-1,)  # -1 = model config's default symbol set
    max_initial_timestamp_index: int = 50

    # acceptance / failure gates
    logprob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float = 2.4

    # temperature-fallback climb (empty tuple => fallback disabled). The fallback
    # pass decodes at beam_size=1 with sampling (``fallback_sampling_topk``), and
    # stops climbing as soon as a rung is confident and non-degenerate.
    temperature_fallback: tuple[float, ...] = (0.2, 0.4, 0.6)
    fallback_sampling_topk: int = 0  # 0 => sample the full distribution

    # per-window language branch (detect_language override)
    language_policy: LanguagePolicy = "per_window_confident"
    language_override_prob: float = 0.7

    # script mask — the one addition on top of the best decoder.
    suppress_cjk_kana: bool = True

    # segmentation / seek backbone
    window_seconds: float = 30.0
    timestamp_resolution: float = 0.02
    min_advance_seconds: float = 20.0
    silence_percentile: float = 20.0

    # confidence-gated long-form context carry
    context_policy: ContextPolicy = "confidence_gated"
    max_context_tokens: int = 200

    # align()-posterior tail trim (loop-tail removal). No-op on backends without align.
    align_tail_trim: bool = True
    align_prob_floor: float = 0.3
    align_min_run: int = 8
    align_trigger_low_logprob: bool = True
    align_trigger_degenerate: bool = True

    # fusion overrides (None => fall back to engine load-time default)
    lm_enabled: bool = False
    alpha: float | None = None
    topk: int | None = None
    fusion_debug: bool = False

    # output opt-in (diagnostics only; do not affect the decode path)
    return_segments: bool = False
    return_scores: bool = False
    return_nbest: bool = False
