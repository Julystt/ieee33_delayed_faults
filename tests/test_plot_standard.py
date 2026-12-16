"""Smoke tests for the shared IEEE plotting standard and exact export sizes."""
import re

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from ieee_plot_standard import (
    IEEE_DOUBLE_COL_IN,
    IEEE_SINGLE_COL_IN,
    PALETTE,
    apply_ieee_style,
    save_ieee_figure,
)


def _pdf_page_width(path):
    match = re.search(
        rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]",
        path.read_bytes(),
    )
    assert match is not None, "PDF MediaBox was not found."
    return float(match.group(1))


def test_ieee_style_and_exact_export_sizes(tmp_path):
    apply_ieee_style()

    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42
    assert plt.rcParams["font.size"] == 8.5
    assert plt.rcParams["text.usetex"] is False
    assert plt.rcParams["savefig.bbox"] is None
    assert PALETTE["blue"] == "#0072B2"

    cases = [
        (IEEE_SINGLE_COL_IN, 252.0, 1050),
        (IEEE_DOUBLE_COL_IN, 515.52, 2148),
    ]

    for index, (width_in, expected_pdf_pt, expected_png_px) in enumerate(cases):
        fig, ax = plt.subplots(figsize=(width_in, 2.5))
        ax.plot([0, 1], [0, 1], label="Example")
        ax.set_xlabel("Input")
        ax.set_ylabel("Output")
        ax.legend()

        paths = save_ieee_figure(fig, tmp_path / f"Fig_test_{index}")
        assert [path.suffix for path in paths] == [".pdf", ".png"]
        assert all(path.is_file() and path.stat().st_size > 0 for path in paths)

        assert abs(_pdf_page_width(paths[0]) - expected_pdf_pt) < 0.01
        with Image.open(paths[1]) as image:
            assert image.width == expected_png_px
