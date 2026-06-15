"""Pure decoding helpers — backend-free units of the best decoder.

These implement the verified ``best_transcribe_phase3_013`` decoding policy:
RMS/silence long-form cut, last-timestamp seek, whole-N-best degeneracy-gated
selection, and the temperature-fallback trigger.  They intentionally stay free
of CTranslate2 imports so they are unit-testable without a model.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from whisper_lm_fusion.config import DecodeOptions


def compression_ratio(text: str) -> float:
    """gzip compression ratio; high values flag degenerate/repetitive output."""
    payload = text.encode("utf-8")
    if not payload:
        return 0.0
    compressed = gzip.compress(payload)
    if not compressed:
        return 0.0
    return len(payload) / len(compressed)


# --- N-best selection ------------------------------------------------------

@dataclass
class Candidate:
    """One raw candidate from a decode branch (a single N-best entry)."""

    token_ids: list[int]
    text: str
    logprob: float
    no_speech_prob: float = 0.0
    source: str = "base"
    language: str | None = None
    temperature: float | None = None
    compression: float = 0.0
    degenerate: bool = False


@dataclass
class Hypothesis:
    """Selected hypothesis and diagnostics for one window."""

    token_ids: list[int]
    text: str
    logprob: float
    degenerate: bool
    no_speech_prob: float
    candidates: list[Candidate] = field(default_factory=list)
    selected_source: str = "base"
    selected_language: str | None = None
    selected_temperature: float | None = None


DecodeText = Callable[[Sequence[int]], str]


def make_candidates(
    scores: Sequence[float],
    sequences_ids: Sequence[Sequence[int]],
    decode_text: DecodeText,
    options: DecodeOptions,
    *,
    no_speech_prob: float = 0.0,
    source: str = "base",
    language: str | None = None,
    temperature: float | None = None,
) -> list[Candidate]:
    """Normalize backend N-best output into selector-ready candidates."""
    candidates: list[Candidate] = []
    for logprob, token_ids in zip(scores, sequences_ids):
        text = decode_text(token_ids).strip()
        cr = compression_ratio(text)
        candidates.append(
            Candidate(
                token_ids=list(token_ids),
                text=text,
                logprob=float(logprob),
                no_speech_prob=float(no_speech_prob or 0.0),
                source=source,
                language=language,
                temperature=temperature,
                compression=cr,
                degenerate=cr > options.compression_ratio_threshold,
            )
        )
    return candidates


def select_candidate(candidates: Sequence[Candidate], options: DecodeOptions) -> Candidate | None:
    """Pick the best candidate across the whole N-best (and any fallback rungs).

    The best decoder's rule (``_is_better``): a non-degenerate hypothesis always
    beats a degenerate one; within a class, higher avg log-prob wins.  So if any
    clean candidate exists, take the highest-logprob clean one; otherwise take the
    highest-logprob candidate overall.
    """
    pool = [c for c in candidates if c.text]
    if not pool:
        return None
    clean = [c for c in pool if not c.degenerate]
    search_pool = clean or pool
    return max(search_pool, key=lambda c: c.logprob)


def hypothesis_from_candidates(
    candidates: Sequence[Candidate],
    options: DecodeOptions,
) -> Hypothesis:
    selected = select_candidate(candidates, options)
    if selected is None:
        return Hypothesis([], "", float("-inf"), True, 0.0, list(candidates))
    return Hypothesis(
        token_ids=list(selected.token_ids),
        text=selected.text,
        logprob=selected.logprob,
        degenerate=selected.degenerate,
        no_speech_prob=selected.no_speech_prob,
        candidates=list(candidates),
        selected_source=selected.source,
        selected_language=selected.language,
        selected_temperature=selected.temperature,
    )


def select_hypothesis(
    scores: Sequence[float],
    sequences_ids: Sequence[Sequence[int]],
    decode_text: DecodeText,
    options: DecodeOptions,
    no_speech_prob: float = 0.0,
) -> Hypothesis:
    """Convenience wrapper: build candidates from one branch and select."""
    candidates = make_candidates(
        scores,
        sequences_ids,
        decode_text,
        options,
        no_speech_prob=no_speech_prob,
        source="base",
    )
    return hypothesis_from_candidates(candidates, options)


def is_confident(logprob: float, no_speech_prob: float, options: DecodeOptions) -> bool:
    """Best decoder's confidence gate: trust a window when its log-prob clears the
    threshold OR the model is confident it is (no-)speech."""
    return (
        logprob >= options.logprob_threshold
        or no_speech_prob >= options.no_speech_threshold
    )


def should_fallback(hyp: Hypothesis, options: DecodeOptions) -> bool:
    """Run the temperature-fallback climb only when the first pass failed.

    Mirrors the best decoder: fall back unless the window is both confident and
    non-degenerate.  An empty ``temperature_fallback`` disables the climb.
    """
    if not options.temperature_fallback:
        return False
    confident = is_confident(hyp.logprob, hyp.no_speech_prob, options)
    return not (confident and not hyp.degenerate)


# --- RMS silence cut -------------------------------------------------------

@dataclass
class FrameEnergy:
    rms: np.ndarray
    hop: int
    silence_floor: float


def frame_energy(audio: np.ndarray, sr: int, options: DecodeOptions) -> FrameEnergy:
    """Per-frame RMS energy and a silence floor percentile."""
    hop = max(int(options.timestamp_resolution * sr), 1)
    n_frames = len(audio) // hop
    if n_frames <= 0:
        return FrameEnergy(np.zeros(0, dtype=np.float64), hop, 0.0)
    frames = audio[: n_frames * hop].astype(np.float64).reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    floor = float(np.percentile(rms, options.silence_percentile))
    return FrameEnergy(rms, hop, floor)


def decide_cut(
    seek: int,
    window: int,
    n: int,
    energy: FrameEnergy,
    sr: int,
    options: DecodeOptions,
) -> tuple[int, bool]:
    """Decide where to cut the current chunk.

    Returns ``(cut_sample, silence_cut)``. A full window prefers an RMS trough
    at/under the silence floor so long utterances aren't split mid-speech.
    """
    hard_end = min(seek + window, n)
    if hard_end != seek + window or energy.rms.size == 0:
        return hard_end, False

    f0 = (seek + int(options.min_advance_seconds * sr)) // energy.hop
    f1 = hard_end // energy.hop
    region = energy.rms[f0:f1]
    if region.size == 0:
        return hard_end, False
    local = int(np.argmin(region))
    if region[local] <= energy.silence_floor:
        cut = max((f0 + local) * energy.hop, seek + 1)
        return cut, True
    return hard_end, False


# --- timestamp seek --------------------------------------------------------

def advance_seek(
    seek: int,
    cut: int,
    chunk_len: int,
    window: int,
    token_ids: Sequence[int],
    timestamp_begin: int,
    sr: int,
    options: DecodeOptions,
    silence_cut: bool,
) -> int:
    """Next seek position. On a silence cut, advance to the cut; otherwise use
    the last emitted timestamp token (bounded) for adaptive advance."""
    if silence_cut:
        return cut

    timestamps = [t - timestamp_begin for t in token_ids if t >= timestamp_begin]
    advance_seconds = options.window_seconds
    if chunk_len >= window and timestamps and timestamps[-1] > 0:
        last_ts = timestamps[-1] * options.timestamp_resolution
        if options.min_advance_seconds <= last_ts <= options.window_seconds:
            advance_seconds = last_ts
    return seek + max(int(advance_seconds * sr), 1)
