"""Smoke tests for the shared IEEE Matplotlib plotting standard."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ieee_plot_standard import (
    IEEE_SINGLE_COL_IN,
    PALETTE,
    apply_ieee_style,
    save_ieee_figure,
)


def test_ieee_style_and_export(tmp_path):
    apply_ieee_style()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42
    assert plt.rcParams["font.size"] == 8.5
    assert PALETTE["blue"] == "#0072B2"

    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 2.5))
    ax.plot([0, 1], [0, 1], label="Example")
    ax.set_xlabel("Input")
    ax.set_ylabel("Output")
    ax.legend()

    paths = save_ieee_figure(fig, tmp_path / "Fig_test")
    assert [path.suffix for path in paths] == [".pdf", ".png"]
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
