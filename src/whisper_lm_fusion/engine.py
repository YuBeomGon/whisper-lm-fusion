"""Engine: ``load()`` once, ``transcribe()`` per request.

The engine owns the verified best long-form pipeline (``best_transcribe_phase3_013``):
windowing, RMS silence cut, last-timestamp seek, per-window detect_language
override, whole-N-best degeneracy-gated selection, beam_size=1 temperature
fallback climb, align()-posterior loop-tail trim, optional CJK/kana script mask,
and confidence-gated context carry.  The decode path is backend-agnostic; the
``DecodeOptions`` defaults reproduce the best decoder (see config.py).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from whisper_lm_fusion import _decode
from whisper_lm_fusion.backends import Backend, create_backend
from whisper_lm_fusion.config import DecodeOptions, FusionOptions, LoadConfig
from whisper_lm_fusion.metadata import load_metadata, verify_metadata
from whisper_lm_fusion.results import Segment, TranscriptionResult


class Engine:
    """A loaded STT engine. Create via :func:`load`, not directly."""

    def __init__(self, backend: Backend, config: LoadConfig) -> None:
        self._backend = backend
        self._tokenizer = backend.tokenizer
        self._config = config
        self._cjk_kana_suppress_cache: tuple[int, ...] | None = None

        tok = self._tokenizer
        self._timestamp_begin = tok.convert_tokens_to_ids("<|0.00|>")
        self._notimestamps = tok.convert_tokens_to_ids("<|notimestamps|>")
        self._startofprev = tok.convert_tokens_to_ids("<|startofprev|>")
        self._eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self._sot = tok.convert_tokens_to_ids("<|startoftranscript|>")

    # -- fusion resolution --------------------------------------------------

    def _resolve_fusion(self, options: DecodeOptions) -> FusionOptions:
        if not options.lm_enabled or self._config.lm_path is None:
            return FusionOptions(enabled=False)
        if not self._backend.supports_fusion:
            raise ValueError(
                f"backend {self._config.backend!r} does not support KenLM fusion"
            )
        alpha = options.alpha if options.alpha is not None else self._config.alpha_default
        topk = options.topk if options.topk is not None else self._config.topk_default
        return FusionOptions(
            enabled=True,
            model_path=self._config.lm_path,
            alpha=alpha,
            asr_topk=topk,
            debug=options.fusion_debug,
        )

    # -- prompt / token constraints ----------------------------------------

    def _build_sot(
        self, options: DecodeOptions, use_timestamps: bool, *, language: str
    ) -> list[int]:
        """Per-window SOT sequence (no context prefix).

        A trailing ``<|notimestamps|>`` puts the decoder in clean-text mode; it is
        omitted only on a dense full window whose seek needs the timestamp channel.
        """
        tok = self._tokenizer
        sot = [
            self._sot,
            tok.convert_tokens_to_ids(f"<|{language}|>"),
            tok.convert_tokens_to_ids(f"<|{options.task}|>"),
        ]
        if not use_timestamps:
            sot = [*sot, self._notimestamps]
        return sot

    def _build_prompt(
        self, active_sot: list[int], context_ids: list[int], options: DecodeOptions
    ) -> list[int]:
        if context_ids and options.context_policy != "off" and options.max_context_tokens > 0:
            return [self._startofprev, *context_ids[-options.max_context_tokens :], *active_sot]
        return list(active_sot)

    def _with_runtime_suppress_tokens(self, options: DecodeOptions) -> DecodeOptions:
        if not options.suppress_cjk_kana:
            return options
        extra = self._cjk_kana_suppress_tokens()
        merged = tuple(dict.fromkeys([*options.suppress_tokens, *extra]))
        if merged == options.suppress_tokens:
            return options
        return replace(options, suppress_tokens=merged)

    def _cjk_kana_suppress_tokens(self) -> tuple[int, ...]:
        if self._cjk_kana_suppress_cache is not None:
            return self._cjk_kana_suppress_cache
        tok = self._tokenizer
        vocab = getattr(tok, "get_vocab", lambda: {})()
        ids: list[int] = []
        for token_id in vocab.values():
            if not isinstance(token_id, int) or token_id < 0:
                continue
            try:
                text = tok.decode([token_id], skip_special_tokens=True)
            except Exception:
                continue
            if _contains_cjk_kana(text):
                ids.append(token_id)
        self._cjk_kana_suppress_cache = tuple(sorted(set(ids)))
        return self._cjk_kana_suppress_cache

    # -- language policy ----------------------------------------------------

    def _language_decision(self, features: Any, options: DecodeOptions) -> str:
        """Per-window language token.

        ``fixed`` always uses the configured base language.  ``per_window_confident``
        overrides it only when detect_language is confidently (>= override_prob)
        another language, leaving ambiguous windows on the base path.
        """
        if options.language_policy == "fixed":
            return options.language
        probs = sorted(
            self._backend.detect_language(features),
            key=lambda p: p.probability,
            reverse=True,
        )
        if not probs:
            return options.language
        top = probs[0]
        if top.language != options.language and top.probability >= options.language_override_prob:
            return top.language
        return options.language

    # -- one-window decoding ------------------------------------------------

    def _decode_once(
        self,
        features: Any,
        prompt: list[int],
        options: DecodeOptions,
        fusion: FusionOptions,
        *,
        source: str,
        language: str,
        temperature: float | None,
    ) -> list[_decode.Candidate]:
        result = self._backend.generate(features, prompt, options=options, fusion=fusion)
        return _decode.make_candidates(
            result.scores,
            result.sequences_ids,
            lambda ids: self._tokenizer.decode(ids, skip_special_tokens=True),
            options,
            no_speech_prob=result.no_speech_prob,
            source=source,
            language=language,
            temperature=temperature,
        )

    def _decode_window(
        self,
        features: Any,
        context_ids: list[int],
        use_timestamps: bool,
        options: DecodeOptions,
        fusion: FusionOptions,
    ) -> _decode.Hypothesis:
        language = self._language_decision(features, options)
        active_sot = self._build_sot(options, use_timestamps, language=language)
        prompt = self._build_prompt(active_sot, context_ids, options)

        # First pass: beam search, read the whole N-best.
        candidates = self._decode_once(
            features,
            prompt,
            options,
            fusion,
            source="base",
            language=language,
            temperature=options.sampling_temperature,
        )
        hyp = _decode.hypothesis_from_candidates(candidates, options)

        # Fallback: temperature climb at beam_size=1, only if the whole beam
        # failed; stop as soon as a rung is confident and non-degenerate.
        if _decode.should_fallback(hyp, options):
            accumulated = list(candidates)
            topk = options.fallback_sampling_topk
            for temp in options.temperature_fallback:
                rung_options = replace(
                    options,
                    beam_size=1,
                    num_hypotheses=1,
                    sampling_topk=topk,
                    sampling_temperature=temp,
                )
                rung = self._decode_once(
                    features,
                    prompt,
                    rung_options,
                    fusion,
                    source="temperature_fallback",
                    language=language,
                    temperature=temp,
                )
                accumulated.extend(rung)
                hyp = _decode.hypothesis_from_candidates(accumulated, options)
                # beam_size=1 / num_hypotheses=1 => exactly one candidate per rung;
                # rung[0] is this rung's own decode (matches the best decoder's
                # per-rung [0] confidence check), not the accumulated winner.
                if rung and _decode.is_confident(
                    rung[0].logprob, rung[0].no_speech_prob, options
                ) and not rung[0].degenerate:
                    break

        return self._maybe_align_trim(features, active_sot, hyp, options)

    def _maybe_align_trim(
        self,
        features: Any,
        active_sot: list[int],
        hyp: _decode.Hypothesis,
        options: DecodeOptions,
    ) -> _decode.Hypothesis:
        if not options.align_tail_trim or not hyp.token_ids:
            return hyp
        trigger = (options.align_trigger_degenerate and hyp.degenerate) or (
            options.align_trigger_low_logprob and hyp.logprob < options.logprob_threshold
        )
        if not trigger:
            return hyp
        text_ids = [t for t in hyp.token_ids if t < self._eot]
        if not text_ids:
            return hyp
        trimmed = self._backend.align_tail_trim(
            features, active_sot, text_ids, options=options
        )
        if not trimmed or trimmed == text_ids:
            return hyp
        text = self._tokenizer.decode(trimmed, skip_special_tokens=True).strip()
        # degenerate is left as selected (matches the best decoder); after a trim
        # trigger the window never seeds context regardless.
        return replace(
            hyp,
            token_ids=list(trimmed),
            text=text,
            selected_source=f"{hyp.selected_source}+align_trim",
        )

    # -- context policy -----------------------------------------------------

    def _update_context(self, hyp: _decode.Hypothesis, options: DecodeOptions) -> list[int]:
        """Seed the next window only from a confident, non-degenerate window;
        otherwise reset (the best decoder never propagates a failed decode)."""
        if options.context_policy == "off":
            return []
        if (
            hyp.token_ids
            and hyp.logprob >= options.logprob_threshold
            and not hyp.degenerate
        ):
            return [t for t in hyp.token_ids if t < self._eot]
        return []

    # -- main loop ----------------------------------------------------------

    def transcribe(
        self,
        audio: np.ndarray,
        sr: int,
        options: DecodeOptions | None = None,
        **overrides: Any,
    ) -> TranscriptionResult:
        """Transcribe ``audio`` (mono float waveform) at sample rate ``sr``."""
        options = _merge_options(options, overrides)
        options = self._with_runtime_suppress_tokens(options)
        fusion = self._resolve_fusion(options)

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return TranscriptionResult(text="")

        window = max(int(options.window_seconds * sr), 1)
        n = len(audio)
        energy = _decode.frame_energy(audio, sr, options)

        texts: list[str] = []
        segments: list[Segment] = []
        scores: list[float] = []
        nbest: list[list[dict[str, object]]] = []
        context_ids: list[int] = []
        seek = 0

        while seek < n:
            cut, silence_cut = _decode.decide_cut(seek, window, n, energy, sr, options)
            chunk = audio[seek:cut]

            features = self._backend.extract_features(chunk, sr)
            use_timestamps = (not silence_cut) and (cut < n)
            hyp = self._decode_window(features, context_ids, use_timestamps, options, fusion)

            if hyp.text:
                texts.append(hyp.text)
            if options.return_scores:
                scores.append(hyp.logprob)
            if options.return_nbest:
                nbest.append([_candidate_to_dict(c) for c in hyp.candidates])
            if options.return_segments:
                segments.append(
                    Segment(
                        text=hyp.text,
                        start=seek / sr,
                        end=cut / sr,
                        logprob=hyp.logprob,
                        no_speech_prob=hyp.no_speech_prob,
                    )
                )

            context_ids = self._update_context(hyp, options)

            seek = _decode.advance_seek(
                seek,
                cut,
                len(chunk),
                window,
                hyp.token_ids,
                self._timestamp_begin,
                sr,
                options,
                silence_cut,
            )

        return TranscriptionResult(
            text=" ".join(texts),
            segments=segments if options.return_segments else None,
            scores=scores if options.return_scores else None,
            nbest=nbest if options.return_nbest else None,
        )


def _candidate_to_dict(candidate: _decode.Candidate) -> dict[str, object]:
    return {
        "text": candidate.text,
        "logprob": candidate.logprob,
        "no_speech_prob": candidate.no_speech_prob,
        "compression": candidate.compression,
        "degenerate": candidate.degenerate,
        "source": candidate.source,
        "language": candidate.language,
        "temperature": candidate.temperature,
        "num_tokens": len(candidate.token_ids),
    }


def _contains_cjk_kana(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF:  # Hiragana + Katakana
            return True
        if 0x3400 <= cp <= 0x4DBF:  # CJK Ext A
            return True
        if 0x4E00 <= cp <= 0x9FFF:  # CJK Unified Ideographs
            return True
        if 0xF900 <= cp <= 0xFAFF:  # CJK Compatibility Ideographs
            return True
    return False


def _merge_options(options: DecodeOptions | None, overrides: dict[str, Any]) -> DecodeOptions:
    base = options or DecodeOptions()
    if not overrides:
        return base
    return replace(base, **overrides)


def load(
    model_path: str | Path,
    lm_path: str | Path | None = None,
    *,
    backend: str = "ct2",
    device: str = "cuda",
    compute_type: str = "float16",
    alpha_default: float = 0.0,
    topk_default: int = 50,
    fusion_mode: str = "topk",
    processor_path: str | Path | None = None,
    verify_lm_metadata: bool = True,
    tokenizer_hash: str | None = None,
    ct2_model_hash: str | None = None,
) -> Engine:
    """Boot an :class:`Engine`."""
    config = LoadConfig(
        model_path=Path(model_path),
        backend=backend,
        lm_path=Path(lm_path) if lm_path is not None else None,
        device=device,
        compute_type=compute_type,
        alpha_default=alpha_default,
        topk_default=topk_default,
        fusion_mode=fusion_mode,
        processor_path=processor_path,
        verify_metadata=verify_lm_metadata,
    )

    if config.lm_path is not None and config.verify_metadata:
        metadata = load_metadata(config.lm_path)
        verify_metadata(
            metadata,
            tokenizer_hash=tokenizer_hash,
            ct2_model_hash=ct2_model_hash,
            strict=True,
        )

    backend_impl = create_backend(config.backend, config)
    return Engine(backend_impl, config)
