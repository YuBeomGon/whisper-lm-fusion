"""Guard: every kwarg the CT2 backend builds is a real Whisper.generate param.

The engine tests mock the backend, so they cannot catch an unsupported generate
kwarg (e.g. a param that exists on CT2's text Generator but not on Whisper.generate).
This test diffs the kwargs we build against the *installed* CTranslate2's
``Whisper.generate`` signature, so a bad addition fails CI without needing a model.
Skips when ctranslate2 is not importable (e.g. core-only install).
"""

from __future__ import annotations

import re

import pytest

from whisper_lm_fusion.backends.ct2 import build_generate_kwargs
from whisper_lm_fusion.config import DecodeOptions, FusionOptions

ct2 = pytest.importorskip("ctranslate2")


def _whisper_generate_params() -> set[str]:
    """Parameter names from the installed Whisper.generate docstring signature."""
    doc = ct2.models.Whisper.generate.__doc__ or ""
    head = doc.split(")", 1)[0]  # up to the closing paren of the signature
    # match `name:` and `name=`/`name,` style tokens inside the signature
    names = set(re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*[:=]", head))
    names.discard("self")
    return names


def test_build_generate_kwargs_are_all_real_whisper_params():
    valid = _whisper_generate_params()
    assert valid, "could not parse Whisper.generate signature from docstring"
    # fusion off => no patched-only lm_fusion_* kwargs in the dict
    kwargs = build_generate_kwargs(DecodeOptions(), FusionOptions(enabled=False))
    unknown = set(kwargs) - valid
    assert not unknown, f"unsupported Whisper.generate kwargs: {sorted(unknown)}"
