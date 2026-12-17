# Copyright (C) 2026 Roland Schneider
# SPDX-License-Identifier: GPL-2.0-or-later
"""Tone curves: make network scans look like the vendor software's.

The iX1600 is sent byte-identical scan parameters by ScanSnap Home and by
panelbeater, yet Home's files look different: Home applies its tone
correction client-side, and not the same one for every sheet. Two curves,
each per-channel levels + gamma fitted to a Home scan of the same sheet by
quantile matching:

  grey thermal receipt (raw paper ~147): brighten, keep the paper grey

    channel   black   white   gamma   residual
    R           0      254    0.80    2.8 levels RMS
    G          28      254    0.62    1.8
    B          36      244    0.54    1.4

  white office paper (raw paper ~244): paper to pure white, text darker

    R          60      230    0.65    1.0
    G          68      236    0.50    1.0
    B          68      236    0.50    1.3

Which one applies is decided per side from the paper tone. Using the receipt
curve on white paper left it slightly blue (246/249/255) and the text grey
(median 96 vs Home's 49); the document curve gives 255/255/255 like Home.

Pillow only (no numpy). Without it the pages are left untouched.
"""
from __future__ import annotations

from typing import Callable

# (black point, white point, gamma) per channel
RECEIPT_CURVE = ((0, 254, 0.80), (28, 254, 0.62), (36, 244, 0.54))
DOCUMENT_CURVE = ((60, 230, 0.65), (68, 236, 0.50), (68, 236, 0.50))
HOME_CURVE = RECEIPT_CURVE  # the original name, kept for callers
WHITE_PAPER = 200  # raw paper grey at or above this gets the document curve
DPI = 300


def _lut(black: int, white: int, gamma: float) -> list[int]:
    span = max(1, white - black)
    out = []
    for v in range(256):
        x = min(1.0, max(0.0, (v - black) / span))
        out.append(int(round(255 * x ** gamma)))
    return out


def _table(curve) -> list[int]:
    table: list[int] = []
    for ch in curve:
        table += _lut(*ch)
    return table


def paper_tone(im) -> int:
    """Median grey of the page: the paper, since text is a minority."""
    hist = im.convert("L").histogram()
    half, seen = sum(hist) / 2, 0
    for v, n in enumerate(hist):
        seen += n
        if seen >= half:
            return v
    return 255


def tone_pages(paths: list[str], log: Callable[[str], None] = print) -> list[str]:
    """Apply the matching Home-like curve to each side in place."""
    try:
        from PIL import Image
    except ImportError:
        log("  tone curve needs Pillow; skipping")
        return paths
    tables = {"document": _table(DOCUMENT_CURVE), "receipt": _table(RECEIPT_CURVE)}
    for p in paths:
        try:
            with Image.open(p) as im:
                dpi = im.info.get("dpi") or (DPI, DPI)
                paper = paper_tone(im)
                kind = "document" if paper >= WHITE_PAPER else "receipt"
                out = im.convert("RGB").point(tables[kind])
            out.save(p, quality=92, dpi=dpi)
            log(f"  tone: {kind} curve (paper {paper})  {p}")
        except Exception as exc:  # noqa: BLE001 -- never lose a scan to a curve
            log(f"  tone curve failed for {p}: {exc}")
    return paths
