"""Export, paired-data and GNN interface checks."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from generate_dataset import run_dataset, STAGES
from graph_data import graph_arrays
from inspect_dataset import inspect
from physics import terminal_residuals


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config["topologies"] = [dict(config["topologies"][1], fault_line_ids=[10, 32])]
    config["fault_r_ohm"] = [0.0]
    output = tmp_path_factory.mktemp("dataset")
    manifest = run_dataset(config, output)
    with np.load(output / "dataset.npz", allow_pickle=False) as d:
        arrays = {k: d[k].copy() for k in d.files}
    samples = [json.loads(line) for line in (output / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    return output, config, manifest, arrays, samples


def test_export_shapes_and_schema(exported):
    output, _, manifest, arrays, samples = exported
    assert manifest["n_physical_events"] == 2
    assert manifest["n_input_samples"] == len(samples) == 4
    assert manifest["candidate_line_ids"] == list(range(37))
    assert manifest["frequency_dynamics_available"] is False
    for name in manifest["files"]:
        assert (output / name).is_file()
    for k, a in arrays.items():
        assert list(a.shape) == manifest["npz_shapes"][k]
        assert a.dtype.kind != "O"
    for s in samples:
        assert s["measurement_source"] == "simulation"
        assert s["fault_time"] is None
        assert s["simulation_trace"]["original_line_id"] == s["fault_line_id"]
        assert set(s["measurements"]) == set(STAGES)


def test_pairs_share_one_physical_measurement(exported):
    _, _, _, arrays, samples = exported
    for event in np.unique(arrays["event_id"]):
        indices = np.flatnonzero(arrays["event_id"] == event)
        assert len(indices) == 2
        a, b = indices
        assert [samples[k]["input_condition"] for k in indices] == ["correct", "delayed"]
        assert samples[a]["measurements"] == samples[b]["measurements"]
        assert samples[a]["measurement_sha256"] == samples[b]["measurement_sha256"]
        for key in ("v_pre_pu", "v_fault_pu", "i_pre_ka", "i_fault_ka", "true_switch_state", "fault_line_id"):
            np.testing.assert_array_equal(arrays[key][a], arrays[key][b])
        np.testing.assert_array_equal(arrays["input_switch_state"][a], arrays["true_switch_state"][a])
        np.testing.assert_array_equal(arrays["input_switch_state"][b], arrays["delayed_switch_state"][b])


def test_json_csv_npz_consistency(exported):
    output, _, _, arrays, samples = exported
    with (output / "measurements.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lookup = {(r["event_id"], r["stage"], r["kind"], r["bus_id"], r["line_id"], r["terminal"]): r for r in rows}
    assert len(lookup) == len(rows)
    for i, s in enumerate(samples):
        for stage, vkey, ikey in zip(STAGES, ("v_pre_pu", "v_fault_pu"), ("i_pre_ka", "i_fault_ka")):
            for v in s["measurements"][stage]["voltage"]:
                b = v["bus_id"]
                np.testing.assert_array_equal(arrays[vkey][i,b], [v["re_pu"],v["im_pu"]])
                r = lookup[(s["event_id"],stage,"voltage",str(b),"","")]
                assert float(r["real"]) == v["re_pu"]
            for v in s["measurements"][stage]["line_terminal_current"]:
                l, side = v["line_id"], ("from","to").index(v["terminal"])
                np.testing.assert_array_equal(arrays[ikey][i,l,side],[v["re_ka"],v["im_ka"]])
                assert (s["event_id"],stage,"line_terminal_current",str(v["bus_id"]),str(l),v["terminal"]) in lookup


def test_missing_values_are_masked(exported):
    _, config, _, arrays, _ = exported
    observed = config["observed_buses"]
    np.testing.assert_array_equal(arrays["bus_mask"][0], np.isin(np.arange(33), observed))
    np.testing.assert_array_equal(arrays["terminal_mask"][0], np.isin(arrays["line_endpoints"], observed))
    for key in ("v_pre_pu","v_fault_pu"):
        np.testing.assert_array_equal(arrays[key][~arrays["bus_mask"]],0)
    for key in ("i_pre_ka","i_fault_ka"):
        np.testing.assert_array_equal(arrays[key][~arrays["terminal_mask"]],0)


def test_graph_excludes_true_topology_and_fault_trace(exported):
    _, _, _, arrays, _ = exported
    graph = graph_arrays(arrays,1)
    assert graph["x"].shape == (33,5)
    assert graph["edge_index"].shape == (2,74)
    assert graph["edge_attr"].shape == (74,8)
    assert graph["candidate_edge_index"].shape == (2,37)
    modified = {k:v.copy() for k,v in arrays.items()}
    modified["true_switch_state"] = ~modified["true_switch_state"]
    modified["fault_location"][:] = 0.1
    modified["fault_line_id"][:] = 36
    other = graph_arrays(modified,1)
    for key in ("x","edge_index","edge_attr","active_edge_index","candidate_edge_index"):
        np.testing.assert_array_equal(graph[key],other[key])
    assert other["y"] == 36


def test_closed_tie_remains_candidate_on_delayed_input(exported):
    _, _, _, arrays, _ = exported
    i = int(np.flatnonzero((arrays["fault_line_id"] == 32)&(arrays["input_condition"]=="delayed"))[0])
    graph = graph_arrays(arrays,i)
    assert graph["y"] == 32
    assert not arrays["input_switch_state"][i,32]
    assert arrays["true_switch_state"][i,32]
    np.testing.assert_array_equal(graph["candidate_edge_index"][:,32],arrays["line_endpoints"][32])


def test_fault_free_consistency_residual(exported):
    output, _, _, arrays, _ = exported
    for i, condition in enumerate(arrays["input_condition"]):
        residual, available = terminal_residuals(arrays,i,stage="pre")
        assert residual.shape == available.shape == (37,2)
        assert available.any()
        assert not np.any(available & ~arrays["terminal_mask"][i])
        magnitude = float(np.max(np.abs(residual[available])))
        assert magnitude < 1e-7 if condition == "correct" else magnitude > 1e-4
    result = inspect(output)
    assert result["paired_measurements_identical"]
    assert result["graph_shapes_valid"]


def test_output_cannot_be_overwritten(exported):
    output, config, _, _, _ = exported
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
    with pytest.raises(FileExistsError):
        run_dataset(config, output)
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}
