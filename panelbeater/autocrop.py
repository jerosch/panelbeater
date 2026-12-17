# Copyright (C) 2026 Roland Schneider
# SPDX-License-Identifier: GPL-2.0-or-later
"""Trim the scanner background around a smaller sheet.

The iX1600 always scans the full A4 window over the network -- the vendor
software crops client-side, which is why its output has no border and ours
did (issue #18).

Two stages:

1. Ink box. The bounding box of dark pixels, plus a small margin. That
   finds the sheet roughly but is blind to where the paper really ends.
2. Paper edge. Grey paper (thermal receipts, recycled stock) is darker than
   the scanner backing. Rows and columns whose median still looks like
   backing are shaved off, so the crop ends flush with the paper the way the
   vendor software's does. On white paper, where backing and sheet are
   indistinguishable, this stage is a no-op and stage 1 stands.

Requires Pillow and numpy, like blank removal. Without them autocrop is
skipped and every side is filed uncropped.
"""
from __future__ import annotations

from typing import Callable

DARK = 150          # grayscale below this counts as ink/paper for stage 1
MIN_HITS = 3        # rows/cols need this many hits; kills dust specks
MARGIN_PX = 8       # stage-1 margin (~0.7 mm at 300 dpi); stage 2 shaves it
FULL_SKIP = 0.98    # crop less than this fraction of the area: leave alone
EDGE_CONTRAST = 8   # paper and backing must differ by this much to find the
                    # edge. The iX1600 backing is ~232 and flat (std 0.5);
                    # white office paper sits only 10-14 levels above it
EDGE_FRACTION = 0.3 # cut where a line is this far from paper toward backing
EDGE_INSET = 3      # px shaved past the detected edge (the edge line itself)
EDGE_RUN = 8        # this many consecutive paper lines mark where paper starts
EDGE_PAPER = 0.1    # a line is "paper" above this share of the best line's
EDGE_LIMIT = 0.45   # never cut more than this share of a side from one edge
SHADOW_DARK = 8     # a line this much darker than paper and backing is the
                    # shadow the scanner draws along a white sheet's edge
MAX_SKEW = 5.0      # deskew searches +-this many degrees
MIN_SKEW = 0.1      # below this a rotation is not worth the resample
DPI = 300           # what the d4 parameter block is fixed at


def available() -> bool:
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except ImportError:
        return False


def _ink_box(g, w: int, h: int):
    import numpy as np

    ink = g < DARK
    rows = np.count_nonzero(ink, axis=1)
    cols = np.count_nonzero(ink, axis=0)
    hit_r = np.nonzero(rows >= MIN_HITS)[0]
    hit_c = np.nonzero(cols >= MIN_HITS)[0]
    if len(hit_r) == 0 or len(hit_c) == 0:
        return None
    top, bottom = int(hit_r[0]), int(hit_r[-1]) + 1
    left, right = int(hit_c[0]), int(hit_c[-1]) + 1
    return (max(0, left - MARGIN_PX), max(0, top - MARGIN_PX),
            min(w, right + MARGIN_PX), min(h, bottom + MARGIN_PX))


def _tones(g):
    """(paper, backing) grey levels, or None when they are indistinguishable.

    Paper is the median of the centre. Backing is whichever outer strip
    (3 lines per side) differs most from the paper: the sheet may touch the
    frame on some sides, and the backing may be brighter (grey thermal
    paper) or darker (white office paper) than the sheet.
    """
    import numpy as np

    h, w = g.shape
    paper = float(np.median(g[h // 3: 2 * h // 3, w // 3: 2 * w // 3]))
    rows = slice(h // 4, 3 * h // 4)
    cols = slice(w // 4, 3 * w // 4)
    sides = [np.median(g[rows, :3]), np.median(g[rows, -3:]),
             np.median(g[:3, cols]), np.median(g[-3:, cols])]
    backing = float(max(sides, key=lambda v: abs(v - paper)))
    if abs(backing - paper) < EDGE_CONTRAST:
        return None
    return paper, backing


def _shave(frac, thr: float, limit: int) -> int:
    """Lines to cut from the start of `frac` (paper fraction per line): up to
    the first run of EDGE_RUN lines that are mostly paper."""
    import numpy as np

    ok = frac > thr
    n = len(ok)
    run = np.convolve(ok.astype(np.int32), np.ones(EDGE_RUN, dtype=np.int32), "valid")
    hits = np.nonzero(run == EDGE_RUN)[0]
    if not len(hits) or hits[0] > limit:
        return 0  # no clear paper start near the edge: cut nothing
    return int(min(hits[0], n))


def _edge_cut(prof, paper: float, backing: float, window: int) -> int | None:
    """Where a light sheet starts along `prof` (line medians, outside first).

    The iX1600 draws a dark shadow line where a sheet's left, right and
    trailing edges meet the backing. That line is the most reliable edge
    marker for white paper, which is only ~10 levels brighter than the
    backing -- too close for a tone test alone. A dark run counts only if
    backing lies just outside it, so a dark letterhead band near the paper
    edge is not mistaken for the shadow. The leading (top) edge has no
    shadow, only a ramp from backing up to paper: there the sheet starts
    where the profile first reaches the paper tone.
    """
    import numpy as np

    p = prof[:window]
    dark = np.nonzero(p < min(paper, backing) - SHADOW_DARK)[0]
    if len(dark):
        first = int(dark[0])
        outside = p[max(0, first - 15): first]
        if first == 0 or np.any(np.abs(outside - backing) <= 4):
            # the shadow run: consecutive dark lines from `first` inward
            last = first
            for i in range(first + 1, len(p)):
                if p[i] < min(paper, backing) - SHADOW_DARK or p[i] < backing - 2:
                    last = i
                else:
                    break
            return last + 1
    reach = np.nonzero(p >= paper - 2)[0]
    if len(reach) and np.all(np.abs(p[: max(1, int(reach[0]) // 2)] - backing) <= 6):
        return int(reach[0])
    return None


def _refine_light_sheet(g, box, paper: float, backing: float):
    """Tighten a white sheet's box to its shadow lines / leading edge."""
    import numpy as np

    h, w = g.shape
    l, t, r, b = box
    cols = np.median(g[h // 4: 3 * h // 4], axis=0)
    rows = np.median(g[:, w // 4: 3 * w // 4], axis=1)
    wc, wr = int(w * 0.08), int(h * 0.08)
    found = [
        _edge_cut(cols, paper, backing, wc),
        _edge_cut(rows, paper, backing, wr),
        _edge_cut(cols[::-1], paper, backing, wc),
        _edge_cut(rows[::-1], paper, backing, wr),
    ]
    i = EDGE_INSET
    if found[0] is not None:
        l = found[0] + i
    if found[1] is not None:
        t = found[1] + i
    if found[2] is not None:
        r = w - found[2] - i
    if found[3] is not None:
        b = h - found[3] - i
    return l, t, r, b


def _paper_box(g):
    """Box around the sheet itself, wherever its tone differs from the
    backing; None if the two cannot be told apart."""
    import numpy as np

    tones = _tones(g)
    if tones is None:
        return None
    paper, backing = tones
    tol = abs(backing - paper) / 2
    mask = np.abs(g.astype(np.int16) - int(paper)) <= tol
    h, w = mask.shape

    def span(fr, size):
        thr = EDGE_PAPER * float(fr.max())
        lim = int(size * EDGE_LIMIT)
        a = _shave(fr, thr, lim)
        b = _shave(fr[::-1], thr, lim)
        return a, size - b

    # columns over the full height, then rows within those columns, then the
    # columns once more within the rows -- a short sheet barely moves a
    # full-height column average, a narrow one a full-width row average.
    l, r = span(mask.mean(axis=0), w)
    t, b = span(mask[:, l:r].mean(axis=1), h)
    l, r = span(mask[t:b].mean(axis=0), w)
    if r - l < w // 10 or b - t < h // 10:
        return None
    if paper > backing:
        l, t, r, b = _refine_light_sheet(g, (l, t, r, b), paper, backing)
    i = EDGE_INSET
    return (l + (i if l else 0), t + (i if t else 0),
            r - (i if r < w else 0), b - (i if b < h else 0))


def _paper_edges(g, box):
    """Shave lines that still look like scanner backing off `box`."""
    import numpy as np

    l, t, r, b = box
    sub = g[t:b, l:r].astype(np.float32)
    sh, sw = sub.shape
    if sh < 40 or sw < 40:
        return box
    # Paper tone from the middle half; text is a minority there, so the
    # median is the paper.
    paper = float(np.median(sub[sh // 4: 3 * sh // 4, sw // 4: 3 * sw // 4]))
    col = np.median(sub, axis=0)
    row = np.median(sub, axis=1)
    backing = float(max(col[:3].max(), col[-3:].max(), row[:3].max(), row[-3:].max()))
    if backing - paper < EDGE_CONTRAST:
        return box  # white on white: no visible edge, keep the ink box
    cut = paper + EDGE_FRACTION * (backing - paper)

    def first_paper(a):
        idx = np.nonzero(a <= cut)[0]
        return int(idx[0]) if len(idx) else 0

    dl = first_paper(col)
    dr = first_paper(col[::-1])
    dt = first_paper(row)
    db = first_paper(row[::-1])
    # Never shave more than a quarter per side -- a safety net against a
    # dark sheet with a pale stripe being mistaken for backing.
    if max(dl, dr) > sw // 4 or max(dt, db) > sh // 4:
        return box
    # A couple of pixels more: the paper edge itself scans as a thin line.
    i = EDGE_INSET
    return (l + dl + i, t + dt + i, r - dr - i, b - db - i)


def skew_angle(im) -> float:
    """Degrees to rotate `im` by (PIL convention) so text lines run level.

    Projection-profile search on a quarter-size ink mask: level text lines
    give the sharpest row profile. Coarse 0.25 deg pass, then 0.05 deg. Returns
    0 when nothing beats level by a clear margin (no text, a photo).
    """
    import numpy as np
    from PIL import Image

    small = im.convert("L").resize((max(1, im.width // 4), max(1, im.height // 4)))
    g = np.asarray(small)
    mask = Image.fromarray(((g < int(np.median(g)) - 50) * 255).astype(np.uint8))

    def score(a: float) -> float:
        r = np.asarray(mask.rotate(a, resample=Image.Resampling.BILINEAR, fillcolor=0), dtype=np.float32)
        prof = r.sum(axis=1)
        return float(((prof[1:] - prof[:-1]) ** 2).sum())

    level = score(0.0)
    if level <= 0:
        return 0.0
    coarse = max(np.arange(-MAX_SKEW, MAX_SKEW + 1e-6, 0.25), key=score)
    fine = max(np.arange(coarse - 0.25, coarse + 0.25 + 1e-6, 0.05), key=score)
    if abs(fine) < MIN_SKEW or score(fine) < level * 1.03:
        return 0.0
    return float(round(fine, 2))


def edge_skew_angle(im) -> float | None:
    """Degrees to rotate `im` by (PIL convention) so the PAPER edges run
    vertical, or None when no paper edge stands out from the backing.

    Grey paper on the brighter backing: per row, the first and last paper
    column trace the left and right edges. A straight-line fit through each
    (middle 80% of the sheet, so torn corners do not count) gives the tilt.
    This is what makes a receipt look straight -- its text is often printed
    a little askew on the strip, and a long narrow sheet gives the
    text-profile method too little to go on.
    """
    import math

    import numpy as np

    g = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = g.shape
    tones = _tones(g)
    if tones is None:
        return None
    paper, backing = tones
    rows = np.arange(0, h, 4)
    mask = np.abs(g[rows] - paper) <= abs(backing - paper) / 2
    # A row is usable when it holds a real stretch of paper (not a few
    # pixels of backing noise that happen to match).
    has = mask.sum(axis=1) > w // 20
    if has.sum() < 50:
        return None
    ys = rows[has]
    sub = mask[has]
    left = sub.argmax(axis=1).astype(np.float32)
    right = (w - 1 - sub[:, ::-1].argmax(axis=1)).astype(np.float32)
    n = len(ys)
    keep = slice(n // 10, n - n // 10)
    ys, left, right = ys[keep].astype(np.float32), left[keep], right[keep]

    def robust_slope(x, y):
        # two passes: fit, drop the worst 20% (tears, staples), refit
        k, c = np.polyfit(x, y, 1)
        res = np.abs(y - (k * x + c))
        ok = res <= np.percentile(res, 80)
        k, c = np.polyfit(x[ok], y[ok], 1)
        spread = float(np.std(y[ok] - (k * x[ok] + c)))
        return float(k), spread

    # An edge glued to the frame (an A4 sheet filling the width) carries no
    # angle; use only edges that are inside the image for most rows.
    fits = []
    for pos in (left, right):
        inside = (pos > 1) & (pos < w - 2)
        if inside.mean() > 0.7:
            fits.append(robust_slope(ys[inside], pos[inside]))
    if not fits or max(s for _, s in fits) > 6:
        return None
    # The two edges of a sheet are parallel; if they disagree, one of them is
    # not an edge (a dark stripe, a fold) -- trust neither.
    if len(fits) == 2 and abs(math.degrees(math.atan(fits[0][0]) - math.atan(fits[1][0]))) > 0.5:
        return None
    k = sum(f[0] for f in fits) / len(fits)
    # x grows downward-right by k per row: rotating by -atan(k) (PIL rotates
    # counter-clockwise for positive angles, y axis pointing down) levels it.
    a = -math.degrees(math.atan(k))
    if abs(a) > MAX_SKEW:
        return None
    return round(a, 2)


def deskew_image(im, log: Callable[[str], None] | None = None, dpi: float = DPI):
    """Rotate so the sheet is level; the new corners get the backing tone.

    Paper edges first, text lines as the fallback (white paper on a white
    backing has no visible edge). The angle is measured on a 300 dpi copy.
    """
    import numpy as np

    probe, _ = _at_300(im, dpi)
    a = edge_skew_angle(probe)
    how = "paper edge"
    if a is None:
        a = skew_angle(probe)
        how = "text lines"
    if abs(a) < MIN_SKEW:
        return im
    g = np.asarray(im.convert("L"))
    edge = np.concatenate([g[:8].ravel(), g[-8:].ravel(), g[:, :8].ravel(), g[:, -8:].ravel()])
    fill = int(np.median(edge))
    if log:
        log(f"  deskew {a:+.2f} deg ({how})")
    from PIL import Image

    fillc = (fill,) * len(im.getbands()) if len(im.getbands()) > 1 else fill
    return im.rotate(a, resample=Image.Resampling.BICUBIC, fillcolor=fillc)


def _at_300(im, dpi: float):
    """A copy of `im` at the 300 dpi every threshold here was tuned on, and
    the factor from the original to it. Detection runs on the copy; boxes
    and angles are mapped back, so 150-600 dpi scans crop the same way."""
    from PIL import Image

    f = DPI / float(dpi or DPI)
    if abs(f - 1.0) < 0.02:
        return im, 1.0
    size = (max(1, round(im.width * f)), max(1, round(im.height * f)))
    return im.resize(size, Image.Resampling.BILINEAR if f > 1 else Image.Resampling.BOX), f


def _dpi_of(im, fallback: float | None) -> float:
    d = im.info.get("dpi")
    if d and d[0] and round(d[0]) not in (72, 96):
        return float(d[0])
    return float(fallback or DPI)


def content_box_image(im, dpi: float = DPI) -> tuple[int, int, int, int] | None:
    """`content_box` for an open image at `dpi`."""
    import numpy as np

    small, f = _at_300(im, dpi)
    box = _content_box_g(np.asarray(small.convert("L")))
    if box is None or f == 1.0:
        return box
    l, t, r, b = box
    w, h = im.size
    return (max(0, int(l / f)), max(0, int(t / f)), min(w, round(r / f)), min(h, round(b / f)))


def content_box(path: str) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) to keep, or None if nothing to crop."""
    from PIL import Image

    with Image.open(path) as im:
        im.load()
        return content_box_image(im, _dpi_of(im, None))


def _content_box_g(g) -> tuple[int, int, int, int] | None:
    h, w = g.shape
    # The sheet against the backing first: flush with the paper, and a page
    # with little text keeps its full size.
    box = _paper_box(g)
    if box is not None:
        return None if box == (0, 0, w, h) else box
    # White on white: no edge to see, fall back to the ink.
    box = _ink_box(g, w, h)
    if box is None:
        return None  # blank or noise-only: leave as is
    box = _paper_edges(g, box)
    l, t, r, b = box
    if (b - t) * (r - l) >= FULL_SKIP * w * h:
        return None  # already (nearly) full-page
    return box


def crop_pages(
    paths: list[str], log: Callable[[str], None] = print, dpi: float | None = None
) -> list[str]:
    """Crop each side in place; returns the (unchanged) list of paths.

    `dpi` is the scan resolution, used when a JPEG does not carry one.
    """
    if not available():
        log("  autocrop needs Pillow and numpy; skipping")
        return paths
    from PIL import Image

    for p in paths:
        try:
            with Image.open(p) as im:
                im.load()
                res = _dpi_of(im, dpi)
                # Straighten first: a sheet fed at an angle otherwise leaves
                # backing wedges along its edges no axis-aligned box removes.
                im = deskew_image(im, log=log, dpi=res)
                box = content_box_image(im, res)
                if box is not None:
                    im = im.crop(box)
                # Keep the resolution: without it img2pdf assumes 96 dpi and
                # the PDF page comes out several times too large.
                im.save(p, quality=92, dpi=(res, res))
            if box is not None:
                log(f"  cropped to paper: {p}")
        except Exception as exc:  # noqa: BLE001 — never lose a scan to a crop
            log(f"  autocrop failed for {p}: {exc}")
    return paths
