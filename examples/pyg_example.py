"""Optional PyTorch Geometric conversion; not needed to generate or test data.

Install torch/torch_geometric for YOUR CPU/CUDA environment separately. No GNN
training or claimed localization result is part of this minimal generator.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_data import load_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "demo" / "dataset.npz")
    args = parser.parse_args()
    try:
        import torch
        from torch_geometric.data import Data
    except ImportError as exc:
        raise SystemExit("Optional example requires torch and torch_geometric in your selected environment.") from exc
    g = load_graph(args.data)
    data = Data(x=torch.from_numpy(g["x"]), edge_index=torch.from_numpy(g["edge_index"]),
                edge_attr=torch.from_numpy(g["edge_attr"]), y=torch.tensor([g["y"]], dtype=torch.long),
                candidate_edge_index=torch.from_numpy(g["candidate_edge_index"]))
    data.event_id = g["event_id"]
    print(data)
    print("Label is one of 37 ORIGINAL physical lines, not a virtual segment ID.")
    print("For plain GCN use active_edge_index; keep all 37 candidate endpoints for the output decoder.")


if __name__ == "__main__":
    main()
