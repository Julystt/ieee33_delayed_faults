"""Export an IEEE-style comparison of the physical and stale input topologies."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ieee_plot_standard import (  # noqa: E402
    IEEE_DOUBLE_COL_IN,
    PALETTE,
    apply_ieee_style,
    save_ieee_figure,
)


def load_lines(data_dir):
    with (data_dir / "lines.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 37:
        raise ValueError(f"Expected 37 physical lines, found {len(rows)}.")
    return rows


def plot_topology_comparison(data_dir, topology_id, output):
    lines = load_lines(data_dir)
    topologies = json.loads((data_dir / "topologies.json").read_text(encoding="utf-8"))
    matches = [item for item in topologies if item["topology_id"] == topology_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one topology_id={topology_id!r}, found {len(matches)}.")
    topology = matches[0]

    graph = nx.Graph()
    graph.add_nodes_from(range(33))
    endpoints = [(int(row["from_bus"]), int(row["to_bus"])) for row in lines]
    graph.add_edges_from(endpoints)
    positions = nx.spring_layout(graph, seed=42)

    apply_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 3.35))
    states = (
        (topology["true_switch_state"], "Physical topology"),
        (topology["delayed_switch_state"], "Stale input topology"),
    )
    for ax, (state, title) in zip(axes, states):
        closed_edges = [edge for edge, closed in zip(endpoints, state) if closed]
        open_edges = [edge for edge, closed in zip(endpoints, state) if not closed]
        nx.draw_networkx_edges(
            graph, positions, edgelist=closed_edges, ax=ax,
            edge_color=PALETTE["blue"], width=1.25,
        )
        nx.draw_networkx_edges(
            graph, positions, edgelist=open_edges, ax=ax,
            edge_color=PALETTE["vermilion"], style="dashed", width=0.95,
        )
        nx.draw_networkx_nodes(
            graph, positions, ax=ax, node_size=75,
            node_color=PALETTE["sky"], edgecolors=PALETTE["charcoal"], linewidths=0.45,
        )
        nx.draw_networkx_labels(
            graph, positions, labels={bus: str(bus + 1) for bus in graph.nodes},
            ax=ax, font_size=6.0, font_family="serif",
        )
        ax.set_title(title)
        ax.set_axis_off()
        ax.set_aspect("equal")

    legend = [
        Line2D([0], [0], color=PALETTE["blue"], lw=1.25, label="Closed line"),
        Line2D([0], [0], color=PALETTE["vermilion"], lw=0.95, ls="--", label="Open line"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_ieee_figure(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "outputs" / "demo",
        help="Dataset directory produced by generate_dataset.py.",
    )
    parser.add_argument(
        "--topology-id", default=None,
        help="Topology to plot; defaults to the first topology in topologies.json.",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "figures" / "Fig_topology_comparison",
        help="Output path without extension; PDF and PNG are written.",
    )
    args = parser.parse_args()
    topology_rows = json.loads((args.data / "topologies.json").read_text(encoding="utf-8"))
    if not topology_rows:
        raise ValueError("topologies.json contains no topology records.")
    topology_id = args.topology_id or topology_rows[0]["topology_id"]
    paths = plot_topology_comparison(args.data, topology_id, args.output)
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()
