"""Per-language character folds applied to BOTH the reference and the ASR text before WER banding.

Parakeet-tdt-0.6b-v3 never writes some characters that correct references use, so every word
carrying one counts as an error:

* el: the final sigma (U+03C2) is dropped outright (not written as U+03C3), and the unknown
  mark U+2047 is emitted here and there.
* ru: "yo" (U+0451) is written as "ye" (U+0435).
* ro: cedilla s/t (U+015F, U+0163) in some references; Parakeet writes comma-below.
"""

from __future__ import annotations

import unicodedata
from functools import lru_cache


FOLDS = {
    "el": str.maketrans("", "", "\u03c2\u2047"),
    "ro": str.maketrans("\u015f\u0163", "\u0219\u021b"),
    "ru": str.maketrans("\u0451", "\u0435"),
}


def fold(text: str, lang: str) -> str:
    """``text`` composed, lower-cased and with the language's characters folded."""
    return unicodedata.normalize("NFC", text or "").lower().translate(FOLDS.get(lang, {}))


@lru_cache(maxsize=1)
def _normalizer():
    # The normaliser the sidecars' asr_wer was computed with.
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    return BasicTextNormalizer(remove_diacritics=False, split_letters=False)


def _wer(ref: str, hyp: str) -> float | None:
    import jiwer

    ref, hyp = (" ".join(_normalizer()(t).split()) for t in (ref, hyp))
    if not ref:
        return None
    return float(jiwer.wer(ref, hyp)) if hyp else 1.0


def refold_wer(stored: float, ref: str, hyp: str, lang: str) -> float:
    """The stored WER moved by what the fold changes; a text the fold does not touch keeps ``stored``.

    A difference rather than a fresh score, so a reference column that differs from the scored
    one in case or punctuation only cannot move a cut.
    """
    table = FOLDS.get(lang, {})
    low = [unicodedata.normalize("NFC", t or "").lower() for t in (ref, hyp)]
    if not any(chr(c) in t for c in table for t in low):  # most cuts: skip the (slow) translate and re-score
        return stored
    new = [t.translate(table) for t in low]
    before, after = _wer(*low), _wer(*new)
    if before is None or after is None:
        return stored
    return max(0.0, stored + after - before)
