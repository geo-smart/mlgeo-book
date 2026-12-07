"""Crops of published figures for lecture 26 (forecasting).

Reads the full figures saved in figs/lec26_forecasting/papers/ (sources and licenses in
SOURCES.md there) and writes one derived crop per slide use. Crop boxes are fractions of the
saved image, so the script is independent of the saved resolution. Only the crops the deck uses are
kept (2026-12-06 review: crops of figures with no SOURCES.md entry were removed from the folder).

Run from the repository root:  pixi run python book/slides/2026/figscripts/lec26_forecasting_paper_crops.py
"""
from pathlib import Path

from PIL import Image, ImageChops

D = Path(__file__).resolve().parents[1] / "figs" / "lec26_forecasting" / "papers"


def trim(im, pad=6):
    diff = ImageChops.difference(im, Image.new("RGB", im.size, "white"))
    bbox = diff.point(lambda v: 255 if v > 12 else 0).getbbox()
    if not bbox:
        return im
    return im.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0),
                    min(bbox[2] + pad, im.width), min(bbox[3] + pad, im.height)))


def frac_crop(im, x0, y0, x1, y1):
    w, h = im.size
    return im.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))


def stack(parts):
    w = max(p.width for p in parts)
    out = Image.new("RGB", (w, sum(p.height for p in parts)), "white")
    y = 0
    for p in parts:
        out.paste(p, ((w - p.width) // 2, y))
        y += p.height
    return out


# (source file, output file, list of fractional boxes stacked top to bottom)
CROPS = [
    ("klotz2022_fig10_hydrograph_quantile_ranges.png", "klotz2022_fig10a_hydrograph_intervals.png", [(0, 0, 1, 0.478)]),
    ("klotz2022_fig8_probability_plot_reliability.png", "klotz2022_fig8a_probability_plot.png", [(0, 0, 1, 0.6)]),
    ("nearing2024_fig3ab_f1_vs_lead_time_1yr_2yr.png", "nearing2024_fig3b_f1_vs_lead_time_2yr.png",
     [(0.405, 0, 0.6, 0.06), (0.515, 0.09, 1, 1)]),
]

if __name__ == "__main__":
    for src, dst, boxes in CROPS:
        im = Image.open(D / src).convert("RGB")
        out = trim(stack([trim(frac_crop(im, *b)) for b in boxes]))
        out.save(D / dst, optimize=True)
        print(f"{dst}\t{out.width}x{out.height}")
