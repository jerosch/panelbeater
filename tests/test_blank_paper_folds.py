"""Blank detection: ink relative to the paper, folds ignored, any resolution."""

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
ImageDraw = pytest.importorskip("PIL.ImageDraw")

from panelbeater import blank  # noqa: E402

A4_IN = (8.27, 11.69)


def page(tmp_path, name, dpi=300, paper=248, draw=None, noise=2.0, seed=1):
    """An A4 side at `dpi`: flat paper tone plus a little sensor noise."""
    w, h = (int(round(v * dpi)) for v in A4_IN)
    rng = np.random.default_rng(seed)
    a = np.clip(paper + rng.normal(0, noise, (h, w)), 0, 255).astype(np.uint8)
    im = Image.fromarray(a).convert("RGB")
    if draw:
        draw(ImageDraw.Draw(im), dpi)
    p = tmp_path / f"{name}.jpg"
    im.save(p, quality=92, dpi=(dpi, dpi))
    return str(p)


def px(inches, dpi):
    return int(round(inches * dpi))


def fold_h(d, dpi, tone=150):
    # a slightly slanted crease across the whole width, 4 px at 300 dpi
    y0, y1 = px(7.8, dpi), px(7.85, dpi)
    d.line([(0, y0), (px(8.27, dpi), y1)], fill=(tone,) * 3, width=max(1, px(4 / 300, dpi)))


def fold_v(d, dpi, tone=160):
    d.line([(px(4.1, dpi), 0), (px(4.12, dpi), px(11.69, dpi))], fill=(tone,) * 3,
           width=max(1, px(4 / 300, dpi)))


def text_line(d, dpi, pt=10):
    """Glyph-like strokes: a run of letters `pt` points high (no font needed)."""
    hgt = px(pt / 72 * 0.7, dpi)  # cap height
    stroke = max(1, px(pt / 72 * 0.09, dpi))
    x, y = px(1.0, dpi), px(4.0, dpi)
    for i in range(24):
        d.line([(x, y), (x, y + hgt)], fill=(30, 30, 30), width=stroke)                  # stem
        if i % 3 == 0:
            d.line([(x, y), (x + hgt // 2, y)], fill=(30, 30, 30), width=stroke)         # bar
        if i % 4 == 1:
            d.line([(x, y + hgt), (x + hgt // 2, y + hgt)], fill=(30, 30, 30), width=stroke)
        x += int(hgt * 0.75)


def signature(d, dpi):
    pts = [(px(2.5 + 0.18 * i, dpi), px(9.0 + (0.15 if i % 2 else -0.12), dpi)) for i in range(9)]
    d.line(pts, fill=(20, 20, 70), width=max(2, px(5 / 300, dpi)))


@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_horizontal_fold_on_blank_back_is_blank(tmp_path, dpi):
    p = page(tmp_path, "fold", dpi, draw=fold_h)
    assert blank.max_block_ink(p) < blank.DEFAULT_THRESHOLD


@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_vertical_fold_is_blank(tmp_path, dpi):
    p = page(tmp_path, "vfold", dpi, draw=fold_v)
    assert blank.max_block_ink(p) < blank.DEFAULT_THRESHOLD


@pytest.mark.parametrize("dpi", [150, 300, 600])
def test_fold_does_not_hide_text(tmp_path, dpi):
    def both(d, dpi):
        fold_h(d, dpi)
        text_line(d, dpi, pt=7)

    p = page(tmp_path, "fold_text", dpi, draw=both)
    assert blank.max_block_ink(p) >= blank.DEFAULT_THRESHOLD


@pytest.mark.parametrize("pt", [7, 10, 14])
def test_a_single_text_line_is_kept(tmp_path, pt):
    p = page(tmp_path, f"text{pt}", 300, draw=lambda d, dpi: text_line(d, dpi, pt))
    assert blank.max_block_ink(p) >= blank.DEFAULT_THRESHOLD


def test_signature_is_kept(tmp_path):
    p = page(tmp_path, "sig", 300, draw=signature)
    assert blank.max_block_ink(p) >= blank.DEFAULT_THRESHOLD


def test_table_grid_with_text_is_kept(tmp_path):
    def grid(d, dpi):
        for k in range(6):
            y = px(3.0 + 0.33 * k, dpi)
            d.line([(px(1, dpi), y), (px(7, dpi), y)], fill=(40, 40, 40), width=2)
        text_line(d, dpi, pt=10)

    p = page(tmp_path, "grid", 300, draw=grid)
    assert blank.max_block_ink(p) >= blank.DEFAULT_THRESHOLD


def crumple(d, dpi):
    """Crumple shading on grey thermal paper: darker than 128, but within 60
    levels of the paper -- what a fixed cut at 128 counted as ink."""
    for k in range(40):
        x, y = px(0.2 * k % 8, dpi), px(0.29 * k % 11.5, dpi)
        d.ellipse([x, y, x + px(0.6, dpi), y + px(0.3, dpi)], fill=(118, 118, 118))


def test_grey_thermal_paper_blank_back_is_blank(tmp_path):
    p = page(tmp_path, "thermal_blank", 300, paper=163, draw=crumple, noise=4.0)
    assert blank.max_block_ink(p) < blank.DEFAULT_THRESHOLD


def test_fixed_cut_keeps_that_thermal_back(tmp_path):
    # Documents the bug the relative cut fixes: at 128 the shading is "ink".
    p = page(tmp_path, "thermal_blank_fixed", 300, paper=163, draw=crumple, noise=4.0)
    assert blank.max_block_ink(p, dark=blank.DARK) >= blank.DEFAULT_THRESHOLD


def test_grey_thermal_paper_print_is_kept(tmp_path):
    p = page(tmp_path, "thermal_print", 300, paper=150,
             draw=lambda d, dpi: text_line(d, dpi, pt=9), noise=4.0)
    assert blank.max_block_ink(p) >= blank.DEFAULT_THRESHOLD


def test_explicit_fixed_cut_still_works(tmp_path):
    p = page(tmp_path, "fixed", 300, draw=lambda d, dpi: text_line(d, dpi, pt=10))
    assert blank.max_block_ink(p, dark=blank.DARK) >= blank.DEFAULT_THRESHOLD
