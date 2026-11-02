"""Verify paired inputs and report measurement-only pre-fault residuals."""
import argparse
import json
from pathlib import Path

import numpy as np

from graph_data import graph_arrays
from physics import terminal_residuals


def inspect(path):
    path = Path(path)
    with np.load(path / "dataset.npz", allow_pickle=False) as data:
        groups = {}
        for event in np.unique(data["event_id"]):
            indices = np.flatnonzero(data["event_id"] == event)
            assert len(indices) == 2, f"Expected a pair for {event}"
            a, b = indices
            assert list(data["input_condition"][indices]) == ["correct", "delayed"]
            for key in ("v_pre_pu", "v_fault_pu", "i_pre_ka", "i_fault_ka", "bus_mask", "terminal_mask",
                        "true_switch_state", "delayed_switch_state", "fault_line_id"):
                np.testing.assert_array_equal(data[key][a], data[key][b])
            np.testing.assert_array_equal(data["input_switch_state"][a], data["true_switch_state"][a])
            np.testing.assert_array_equal(data["input_switch_state"][b], data["delayed_switch_state"][b])
        for i in range(len(data["sample_id"])):
            graph = graph_arrays(data, i)
            assert graph["x"].shape == (33, 5) and graph["edge_index"].shape == (2, 74)
            assert graph["edge_attr"].shape == (74, 8) and graph["active_edge_index"].shape == (2, 64)
            assert 0 <= graph["y"] < 37
            r, mask = terminal_residuals(data, i, stage="pre")
            key = f"{data['topology_id'][i]} / {data['input_condition'][i]}"
            assumed_closed = data["input_switch_state"][i, :, None]
            item = groups.setdefault(key, {"samples": 0, "available_terminal_constraints": int(mask.sum()),
                                           "available_closed_line_constraints": int((mask & assumed_closed).sum()),
                                           "available_open_line_constraints": int((mask & ~assumed_closed).sum()),
                                           "max_pre_fault_residual_ka": 0.0})
            item["samples"] += 1
            if mask.any():
                item["max_pre_fault_residual_ka"] = max(item["max_pre_fault_residual_ka"], float(np.max(abs(r[mask]))))
        return {"paired_measurements_identical": True, "graph_shapes_valid": True,
                "n_physical_events": len(np.unique(data["event_id"])), "n_input_samples": len(data["sample_id"]),
                "pre_fault_constraint_diagnostic": groups,
                "note": "Diagnostic only; channel availability differs by input topology. No localization accuracy is claimed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "outputs" / "demo")
    args = parser.parse_args()
    print(json.dumps(inspect(args.data), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
