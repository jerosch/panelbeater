# Copyright (C) 2026 Jenna Nelson
# SPDX-License-Identifier: GPL-2.0-or-later
"""Decide which scanned sides are blank, so a duplex scan of one-sided paper
does not produce a document that is half empty.

sane-backends already does this -- the fujitsu backend's `swskip` option, via
sanei_magic_isBlank2() -- but scanning over the network means none of that code
is in our path. This borrows its good idea and drops the part that does not
survive real ScanSnap output.

The good idea is that the test must be LOCAL. sanei_magic_isBlank2 splits the
page into half-inch blocks and keeps the page if any single block is dark
enough. A whole-page average dilutes a signature or a corner stamp into
nothing; a block test catches it.

Where it differs: SANE measures mean darkness, paper background included. On
real iX1500 scans the paper is not white, and that swamps the signal --

                        SANE block darkness        block ink fraction
                        max      median            max      median
    page with text    20.539%    4.447%          17.221%    0.000%
    blank reverse      7.885%    4.687%           0.000%    0.000%

The paper alone accounts for ~4.5% darkness on both, so the blank page's
darkest block outranks the text page's median. A threshold has to thread
between 7.9 and 20.5, and greyer paper closes the gap. Counting the fraction of
pixels that are actually ink removes the background term: a blank side measures
exactly zero.

Requires Pillow and numpy. Without them blank removal is skipped and every side
is kept, which is the safe direction.
"""

from __future__ import annotations

from typing import Callable, Sequence

# Percent of a single block that must be ink for the page to count as content.
# A block is half an inch square: 144x144 = 20,736 px at 300 dpi. One character
# of 300 dpi text fills roughly 1.2% of that, so this catches a page bearing a
# single character, while a 10x10 dust speck (0.48%) does not trip it.
DEFAULT_THRESHOLD = 0.5
DARK = 128  # fixed ink cut, used only when a caller passes `dark` explicitly
DPI = 300  # assumed for a page whose JPEG does not say

# Ink is measured RELATIVE to the paper: a pixel counts when it is REL_DARK
# levels darker than the side's median tone. A fixed cut at 128 failed on grey
# thermal paper (iX1600 over Wi-Fi): the blank, crumpled back of a fuel
# receipt (paper ~163) measured 2.6% "ink" and was kept, while the vendor
# software dropped it. Relative to the paper the same back measures 0.12%,
# its printed front 41%. On white paper the cut moves up to ~185, which also
# catches faint pencil that 128 missed; show-through stays well short of 60
# levels.
REL_DARK = 60
DARK_MIN, DARK_MAX = 60, 200  # clamp for very dark or very light sheets

# Folds. A letter folded for its envelope scans its crease as a thin line
# across the sheet. On the blank back of a real A4 letter that line put 1.6%
# ink into each half-inch block it crossed, so the side was kept (the vendor
# software drops it). Before measuring, a line is removed when it is
#   long:  at least LINE_FILL of a one-inch window along it is ink,
#   thin:  no stroke THICK_IN tall,
#   alone: BAND_IN on each side, past its own soft edge (GAP_IN), is nearly
#          empty (under QUIET).
# The last test is what keeps text intact: text always has more strokes a few
# lines above or below. Measured: real text fronts unchanged; 7 pt text, a
# signature and a table grid kept; the creased back 1.57% -> 0.24%, a vertical
# fold 3.27% -> 0.24%. A side bearing nothing but one thin rule now counts as
# blank. About 0.5 s per A4 side at 300 dpi. Lengths are in inches and scale
# with the page's resolution.
LINE_IN = 1.0
LINE_FILL = 0.2
THICK_IN = 11 / 300
GAP_IN = 6 / 300
BAND_IN = 13 / 300
EDGE_IN = 7 / 300
QUIET = 0.03


def _moving_mean(a, n: int, axis: int):
    """Centred moving average along `axis`, zero-padded (via cumsum)."""
    import numpy as np

    n = max(1, n)
    a = np.moveaxis(a.astype(np.float32), axis, -1)
    pad = n // 2
    p = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(pad + 1, n - pad - 1)])
    c = np.cumsum(p, axis=-1)
    return np.moveaxis((c[..., n:] - c[..., :-n]) / n, -1, axis)


def _shift(a, k: int, axis: int):
    """`a` moved by k along `axis`, zero-filled."""
    import numpy as np

    out = np.zeros_like(a)
    if k == 0:
        return a.copy()
    dst = [slice(None)] * a.ndim
    src = [slice(None)] * a.ndim
    if k > 0:
        dst[axis], src[axis] = slice(k, None), slice(None, -k)
    else:
        dst[axis], src[axis] = slice(None, k), slice(-k, None)
    out[tuple(dst)] = a[tuple(src)]
    return out


def strip_lines(ink, dpi: int = DPI):
    """`ink` without lone, long, thin lines (folds, creases), both directions."""
    px = lambda inches: max(1, int(round(inches * dpi)))  # noqa: E731
    line_len, thick_n, band_n, edge_n = px(LINE_IN), px(THICK_IN), px(BAND_IN), px(EDGE_IN)
    off = px(GAP_IN) + band_n // 2 + 1
    out = ink.copy()
    for along_ax, across_ax in ((1, 0), (0, 1)):
        cover = _moving_mean(ink, line_len, along_ax)
        band = _moving_mean(cover, band_n, across_ax)
        lonely = (_shift(band, off, across_ax) < QUIET) & (_shift(band, -off, across_ax) < QUIET)
        thick = _moving_mean(ink, thick_n, across_ax) >= 0.999
        core = ink & (cover > LINE_FILL) & lonely & ~thick
        # The window that found the line is only partly full at its ends and
        # across gaps: take everything along it, then its soft edge.
        line = ink & (_moving_mean(core, line_len, along_ax) > 0) & ~thick
        out &= ~(_moving_mean(line, edge_n, across_ax) > 0)
    return out


def available() -> bool:
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError:
        return False
    return True


def max_block_ink(path: str, dark: int | None = None, dpi: int | None = None) -> float:
    """Ink percentage of the densest half-inch block on the page.

    The block is sized from the resolution the page's JPEG carries. A block
    fixed at its 300 dpi size would judge a 600 dpi page on quarter-inch
    blocks. `dark=None` (the default) derives the ink cut from the paper tone;
    pass a number for a fixed cut.
    """
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        if dpi is None:
            dpi = int(round(im.info.get("dpi", (DPI, DPI))[0])) or DPI
        a = np.asarray(im.convert("L"), dtype=np.uint8)
    if dark is None:
        paper = int(np.median(a))
        dark = max(DARK_MIN, min(DARK_MAX, paper - REL_DARK))

    ink = strip_lines(a < dark, dpi)

    quarter = dpi // 4 // 8 * 8  # border to ignore, as sanei_magic does
    half = quarter * 2  # block edge: half an inch
    h, w = a.shape
    yb, xb = (h - half) // half, (w - half) // half
    if yb < 1 or xb < 1:  # page smaller than one block: measure it whole
        return 100.0 * float(ink.mean())

    core = ink[quarter : quarter + yb * half, quarter : quarter + xb * half]
    blocks = core.reshape(yb, half, xb, half)
    return 100.0 * float(blocks.mean(axis=(1, 3)).max())


def keep_pages(
    paths: Sequence[str],
    threshold: float = DEFAULT_THRESHOLD,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Which of these sides are worth keeping. Never returns an empty list."""
    if not available():
        log("  blank removal needs Pillow and numpy; keeping every side")
        return list(paths)

    scored: list[tuple[str, float]] = []
    for p in paths:
        try:
            scored.append((p, max_block_ink(p)))
        except Exception as exc:  # noqa: BLE001 -- an unreadable page is kept
            log(f"  {p}: unreadable ({exc}) -- keeping")
            scored.append((p, float("inf")))

    keep = [(p, v) for p, v in scored if v >= threshold]

    # Everything looked blank: the threshold is wrong, or the scan failed.
    # Dropping the lot would throw the document away without saying so.
    if scored and not keep:
        log(f"  all {len(scored)} side(s) look blank -- keeping them all")
        keep = list(scored)

    kept = {p for p, _ in keep}
    for p, v in scored:
        shown = "unreadable" if v == float("inf") else f"{v:7.3f}% ink"
        log(f"  {'keep ' if p in kept else 'BLANK'} {shown}  {p}")
    return [p for p, _ in keep]
