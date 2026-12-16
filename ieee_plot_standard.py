"""Shared IEEE publication plotting style and export helpers.

Requires matplotlib, numpy, and SciencePlots. SciencePlots is used without
LaTeX so figures can be generated in a standard Windows/PyCharm environment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  (registers the SciencePlots style sheets)
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# IEEE Transactions column widths, in inches.
IEEE_SINGLE_COL_IN: float = 3.50
IEEE_DOUBLE_COL_IN: float = 7.16

FIGSIZE_SINGLE_STANDARD: tuple[float, float] = (IEEE_SINGLE_COL_IN, 2.55)
FIGSIZE_DOUBLE_1X2: tuple[float, float] = (IEEE_DOUBLE_COL_IN, 3.10)
FIGSIZE_DOUBLE_3X1: tuple[float, float] = (IEEE_DOUBLE_COL_IN, 5.20)
FIGSIZE_DOUBLE_4X1: tuple[float, float] = (IEEE_DOUBLE_COL_IN, 6.20)

# Okabe-Ito colorblind-safe palette.
OKABE_ITO: list[str] = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#333333",
]

PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "deep_navy": "#003F5C",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "charcoal": "#333333",
    "muted_gray": "#666666",
    "border_blue": "#1B4F72",
}

PASTEL_ZONE_COLORS: list[str] = [
    "#D4EFDF",
    "#FCF3CF",
    "#FADBD8",
]

METHOD_LINE_PRESETS: list[tuple[str, str, float]] = [
    (OKABE_ITO[0], "-", 1.65),
    (OKABE_ITO[1], "--", 1.20),
    (OKABE_ITO[2], "-.", 1.20),
    (OKABE_ITO[3], ":", 1.30),
    (OKABE_ITO[4], "-.", 1.15),
    (OKABE_ITO[6], "--", 1.10),
]


def apply_ieee_style(
    font_scale: float = 1.0,
    enable_grid: bool = True,
    enable_chinese: bool = False,
) -> None:
    """Apply SciencePlots science/IEEE styles and project-specific IEEE settings.

    The no-latex style avoids a TeX installation requirement. The explicit
    rcParams below retain the project's font, color, and sizing conventions.
    """
    plt.style.use(["science", "ieee", "no-latex"])

    serif_list = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
    if enable_chinese:
        serif_list = [
            "Times New Roman",
            "SimSun",
            "STIXGeneral",
            "Microsoft YaHei",
            "DejaVu Serif",
        ]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serif_list,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 8.5 * font_scale,
            "axes.titlesize": 9.0 * font_scale,
            "axes.labelsize": 8.5 * font_scale,
            "xtick.labelsize": 7.5 * font_scale,
            "ytick.labelsize": 7.5 * font_scale,
            "legend.fontsize": 7.5 * font_scale,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "axes.grid": enable_grid,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
            "savefig.dpi": 300,
            # Keep the physical canvas dimensions; never auto-crop to content.
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_ieee_figure(
    fig: Figure,
    out_stem: str | Path,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Save vector and raster figures without changing the requested canvas size.

    At 300 dpi, the standard 3.50-in single column exports to 1050 px and the
    7.16-in double column exports to 2148 px. PDF page widths are 252 pt and
    515.52 pt, respectively.
    """
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        out_path = stem.with_suffix(f".{ext}")
        save_kwargs: dict[str, object] = {
            "format": ext,
            "bbox_inches": None,
            "pad_inches": 0.0,
        }
        if ext in {"png", "jpg", "jpeg", "tif", "tiff"}:
            save_kwargs["dpi"] = dpi
        fig.savefig(out_path, **save_kwargs)
        saved_paths.append(out_path)

    if close:
        plt.close(fig)
    return saved_paths


def style_colored_yaxis(
    ax_right: Axes,
    color: str = OKABE_ITO[1],
    ylabel: str | None = None,
) -> None:
    """Style a secondary y-axis and disable its overlapping grid."""
    if ylabel is not None:
        ax_right.set_ylabel(ylabel, color=color)
    ax_right.tick_params(axis="y", colors=color, labelcolor=color)
    ax_right.grid(False)


def combine_twin_legends(
    ax_left: Axes,
    ax_right: Axes,
    loc: str = "upper left",
    fontsize: float = 6.0,
    ncol: int = 1,
) -> mpl.legend.Legend:
    """Merge legend entries from two twinned y-axes."""
    h1, l1 = ax_left.get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    return ax_left.legend(
        h1 + h2,
        l1 + l2,
        loc=loc,
        fontsize=fontsize,
        ncol=ncol,
        framealpha=0.92,
    )


def add_event_markers(
    axes: Axes | Iterable[Axes],
    vline_times: Sequence[float] = (),
    spans: Sequence[tuple[float, float]] = (),
    span_color: str = OKABE_ITO[1],
    span_alpha: float = 0.14,
) -> None:
    """Add event lines and shaded windows consistently across subplots."""
    ax_list = [axes] if isinstance(axes, Axes) else list(axes)
    for ax in ax_list:
        for t_ev in vline_times:
            ax.axvline(t_ev, color="#666666", linestyle=":", linewidth=0.8)
        for t0, t1 in spans:
            ax.axvspan(t0, t1, color=span_color, alpha=span_alpha)
