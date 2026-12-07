"""OCR text normalisation shared by every reader that matches on-screen labels."""

import unicodedata

from opencc import OpenCC

_SIMPLIFY = OpenCC("t2s")


def simplified(text: str) -> str:
    """NFKC-normalise then fold traditional glyphs to simplified.

    The OCR mixes traditional and simplified forms for the same on-screen label,
    so every comparison must pass through here.
    """
    return _SIMPLIFY.convert(unicodedata.normalize("NFKC", text))


def label_key(text: str) -> str:
    """Folded, case-insensitive, alphanumeric-only key for exact label matching."""
    return "".join(c for c in simplified(text).casefold() if c.isalnum())
