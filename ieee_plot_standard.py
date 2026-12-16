"""Universal IEEE Transactions Publication-Quality Matplotlib Plotting Standard.

Zero project-specific dependencies: requires only \`matplotlib\` and \`numpy\`
(with optional \`pandas\` support for LaTeX/CSV table export).

Quick Start in Any Project:
---------------------------
    from ieee_plot_standard import (
        IEEE_SINGLE_COL_IN,
        IEEE_DOUBLE_COL_IN,
        OKABE_ITO,
        PALETTE,
        apply_ieee_style,
        combine_twin_legends,
        save_ieee_figure,
        style_colored_yaxis,
    )

    apply_ieee_style()
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COL_IN, 2.5))
    ax.plot(x, y, color=PALETTE["blue"], label="Proposed")
    ax.legend()
    fig.tight_layout()
    save_ieee_figure(fig, "output/Fig1_demo")
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# =============================================================================
# 1. IEEE Standard Column Dimensions (Inches)
# =============================================================================
IEEE_SINGLE_COL_IN: float = 3.50   # Single-column figure width (88.9 mm)
IEEE_DOUBLE_COL_IN: float = 7.16   # Double-column figure width (181.9 mm)

# Recommended standard figure sizes (width, height) in inches
FIGSIZE_SINGLE_STANDARD: tuple[float, float] = (IEEE_SINGLE_COL_IN, 2.55)
FIGSIZE_DOUBLE_1X2: tuple[float, float] = (IEEE_DOUBLE_COL_IN, 3.10)
FIGSIZE_DOUBLE_3X1: tuple[float, float] = (IEEE_DOUBLE_COL_IN, 5.20)
FIGSIZE_DOUBLE_4X1: tuple[float, float] = (IEEE_DOUBLE_COL_IN, 6.20)

# =============================================================================
# 2. Colorblind-Safe Academic Palette (Okabe-Ito + Semantic Aliases)
# =============================================================================
OKABE_ITO: list[str] = [
    "#0072B2",  # [0] Academic Blue     -> Proposed method / primary certified bound
    "#D55E00",  # [1] Vermilion Orange  -> Key baseline / violation alert / right Y-axis
    "#009E73",  # [2] Bluish Green      -> Secondary baseline / stable scatter markers
    "#CC79A7",  # [3] Reddish Purple    -> Third baseline / ablation curve / auxiliary axis
    "#E69F00",  # [4] Amber Orange      -> Danger wedge / transition zone fill
    "#56B4E9",  # [5] Sky Blue          -> Theoretical upper-bound bar / background band
    "#333333",  # [6] Charcoal Gray     -> Classical baseline (e.g., PID) / reference line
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

# Soft pastel fills for discrete phase/regime maps (e.g., Region I / II / III)
PASTEL_ZONE_COLORS: list[str] = [
    "#D4EFDF",  # Soft Mint Green  (Safe / Certified Region I)
    "#FCF3CF",  # Soft Warm Yellow (Conditional / Dwell-Time Region II)
    "#FADBD8",  # Soft Coral Pink  (Unstable / Forbidden Region III)
]

# Dual encoding (color + linestyle + linewidth) for multi-method comparisons
METHOD_LINE_PRESETS: list[tuple[str, str, float]] = [
    (OKABE_ITO[0], "-", 1.65),   # Proposed (solid, boldest, plot with zorder=10)
    (OKABE_ITO[1], "--", 1.20),  # Baseline 1 (dashed)
    (OKABE_ITO[2], "-.", 1.20),  # Baseline 2 (dash-dot)
    (OKABE_ITO[3], ":", 1.30),   # Baseline 3 (dotted)
    (OKABE_ITO[4], "-.", 1.15),  # Baseline 4
    (OKABE_ITO[6], "--", 1.10),  # Classical Baseline (dark gray dashed)
]


# =============================================================================
# 3. Global rcParams Configuration
# =============================================================================
def apply_ieee_style(
    font_scale: float = 1.0,
    enable_grid: bool = True,
    enable_chinese: bool = False,
) -> None:
    """Configure Matplotlib rcParams for IEEE Transactions publication figures.

    Parameters
    ----------
    font_scale : float, default 1.0
        Multiplier for all font sizes (use 1.0 for strict IEEE 8-9 pt print scale,
        or 1.15-1.25 when exporting slides/posters).
    enable_grid : bool, default True
        Enable subtle light-gray background grid on primary axes.
    enable_chinese : bool, default False
        If True, appends SimSun / Microsoft YaHei fallback so Chinese characters
        and Times New Roman + STIX math render cleanly together (for Chinese journals).
    """
    serif_list = ["Times New Roman", "STIXGeneral", "DejaVu Serif"]
    if enable_chinese:
        serif_list = ["Times New Roman", "SimSun", "STIXGeneral", "Microsoft YaHei", "DejaVu Serif"]

    plt.rcParams.update(
        {
            # Typography & Math (STIX matches Times New Roman without requiring TeXLive)
            "font.family": "serif",
            "font.serif": serif_list,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            # 5-tier font size hierarchy
            "font.size": 8.5 * font_scale,
            "axes.titlesize": 9.0 * font_scale,
            "axes.labelsize": 8.5 * font_scale,
            "xtick.labelsize": 7.5 * font_scale,
            "ytick.labelsize": 7.5 * font_scale,
            "legend.fontsize": 7.5 * font_scale,
            # Line & frame geometry
            "lines.linewidth": 1.3,
            "lines.markersize": 4.5,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            # Subtle non-intrusive grid
            "axes.grid": enable_grid,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
            # Legend box appearance
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            # Colorblind-safe cycle
            "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
            # Vector & high-DPI export compliance (Type 42 TrueType embeds editable text!)
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


# =============================================================================
# 4. Figure & Table Export Helpers
# =============================================================================
def save_ieee_figure(
    fig: Figure,
    out_stem: str | Path,
    formats: Sequence[str] = ("pdf", "png"),
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Save a figure simultaneously in vector (.pdf/.svg/.eps) and raster (.png) formats.

    Note: \`pdf.fonttype = 42\` ensures the exported PDF passes IEEE PDF eXpress
    and remains 100% text-editable in Adobe Illustrator / Inkscape / Visio.
    """
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        out_path = stem.with_suffix(f".{ext}")
        save_kwargs: dict[str, object] = {"format": ext, "bbox_inches": "tight", "pad_inches": 0.03}
        if ext in {"png", "jpg", "jpeg", "tif", "tiff"}:
            save_kwargs["dpi"] = dpi
        fig.savefig(out_path, **save_kwargs)
        saved_paths.append(out_path)

    if close:
        plt.close(fig)
    return saved_paths


def style_colored_yaxis(ax_right: Axes, color: str = OKABE_ITO[1], ylabel: str | None = None) -> None:
    """Style a secondary \`twinx()\` axis with matching label/tick color and disabled grid overlap."""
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
    """Merge legend handles from \`ax_left\` and \`ax_right\` (\`twinx()\`) into one clean legend box."""
    h1, l1 = ax_left.get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    return ax_left.legend(h1 + h2, l1 + l2, loc=loc, fontsize=fontsize, ncol=ncol, framealpha=0.92)


def add_event_markers(
    axes: Axes | Iterable[Axes],
    vline_times: Sequence[float] = (),
    spans: Sequence[tuple[float, float]] = (),
    span_color: str = OKABE_ITO[1],
    span_alpha: float = 0.14,
) -> None:
    """Add synchronized vertical event lines and fault/audit shaded windows across subplots."""
    ax_list = [axes] if isinstance(axes, Axes) else list(axes)
    for ax in ax_list:
        for t_ev in vline_times:
            ax.axvline(t_ev, color="#666666", linestyle=":", linewidth=0.8)
        for t0, t1 in spans:
            ax.axvspan(t0, t1, color=span_color, alpha=span_alpha)
