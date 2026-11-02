"""Generate paired correct/delayed graph inputs from single physical events."""
import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform

import numpy as np

from grid33 import N_BUS, N_LINE, build_network, reconfigure, simulate_event, switch_state, validate_radial

ROOT = Path(__file__).resolve().parent
STAGES = ("pre_fault_power_flow", "fault_iec60909_type_c")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty export: {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rectangular(value):
    return np.stack((value.real, value.imag), axis=-1)


def _observations(event, observed, terminal_mask, endpoints):
    result = {}
    for stage, v_key, i_key in zip(STAGES, ("v_pre_pu", "v_fault_pu"), ("i_pre_ka", "i_fault_ka")):
        voltage, currents = [], []
        for bus in observed:
            v = event[v_key][bus]
            voltage.append({"bus_id": bus, "re_pu": float(v.real), "im_pu": float(v.imag),
                            "vm_pu": float(abs(v)), "va_degree": float(np.angle(v, deg=True))})
        for lid, side in np.argwhere(terminal_mask):
            i = event[i_key][lid, side]
            currents.append({"line_id": int(lid), "terminal": ("from", "to")[side],
                             "bus_id": int(endpoints[lid, side]), "re_ka": float(i.real),
                             "im_ka": float(i.imag), "i_ka": float(abs(i)),
                             "angle_degree": float(np.angle(i, deg=True))})
        result[stage] = {"voltage": voltage, "line_terminal_current": currents}
    return result


def _measurement_csv_rows(event_id, measurements):
    rows = []
    for stage, values in measurements.items():
        for v in values["voltage"]:
            rows.append({"event_id": event_id, "stage": stage, "kind": "voltage", "bus_id": v["bus_id"],
                         "line_id": "", "terminal": "", "real": v["re_pu"], "imag": v["im_pu"],
                         "magnitude": v["vm_pu"], "angle_degree": v["va_degree"], "unit": "pu"})
        for i in values["line_terminal_current"]:
            rows.append({"event_id": event_id, "stage": stage, "kind": "line_terminal_current",
                         "bus_id": i["bus_id"], "line_id": i["line_id"], "terminal": i["terminal"],
                         "real": i["re_ka"], "imag": i["im_ka"], "magnitude": i["i_ka"],
                         "angle_degree": i["angle_degree"], "unit": "kA"})
    return rows


def run_dataset(config, out_dir):
    """Write a small reproducible dataset. Fails instead of silently skipping cases."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}. Choose a new --output.")
    base = build_network(config["source_s_sc_mva"], config["source_rx"])
    initial = switch_state(base)
    endpoints = base.line[["from_bus", "to_bus"]].to_numpy(dtype=np.int64)
    observed = config["observed_buses"]
    if not observed or len(observed) != len(set(observed)) or any(type(b) is not int or b not in range(N_BUS) for b in observed):
        raise ValueError("observed_buses must contain unique integers from 0 through 32.")
    observed = sorted(observed)
    bus_mask = np.isin(np.arange(N_BUS), observed)
    if config["current_sensor_policy"] != "all_terminals_at_observed_buses":
        raise ValueError("Supported current sensor policy: all_terminals_at_observed_buses.")
    terminal_mask = np.isin(endpoints, observed)
    terminals = [{"line_id": int(l), "terminal": ("from", "to")[s], "bus_id": int(endpoints[l, s])}
                 for l, s in np.argwhere(terminal_mask)]
    specs = config["topologies"]
    ids = [s["topology_id"] for s in specs]
    if not specs or len(set(ids)) != len(ids):
        raise ValueError("Use nonempty, unique topology_id values.")
    for key in ("fault_locations", "fault_r_ohm", "load_scales"):
        if not config[key]:
            raise ValueError(f"{key} cannot be empty.")
    samples, flat_rows, measurement_rows, event_audits, topology_rows = [], [], [], [], []
    arrays = {k: [] for k in ("v_pre_pu", "v_fault_pu", "i_pre_ka", "i_fault_ka")}
    event_number = 0
    # Small explicit nested grid; extend the JSON configuration to generate more data.
    for spec in specs:
        if ("close_line" in spec) != ("open_line" in spec):
            raise ValueError("A reconfiguration requires both close_line and open_line.")
        true_net = reconfigure(base, spec["close_line"], spec["open_line"]) if "close_line" in spec else base
        true_state = switch_state(true_net)
        fault_lines = spec["fault_line_ids"]
        if not fault_lines or len(set(fault_lines)) != len(fault_lines):
            raise ValueError("fault_line_ids must be nonempty and unique in each topology.")
        for lid in fault_lines:
            if type(lid) is not int or lid not in range(N_LINE) or not true_state[lid]:
                raise ValueError(f"Invalid/unenergized fault line {lid} in {spec['topology_id']}.")
        topology_rows.append({**spec, **validate_radial(true_net),
                              "true_switch_state": true_state.tolist(),
                              "delayed_switch_state": initial.tolist(),
                              "delayed_topology_id": "case33bw_initial",
                              "stale_switch_count": int(np.count_nonzero(true_state != initial))})
        grid = itertools.product(fault_lines, config["fault_locations"], config["fault_r_ohm"], config["load_scales"])
        for line_id, location, rf, scale in grid:
            event_id = f"event_{event_number:05d}"
            event_number += 1
            event = simulate_event(true_net, line_id, location, rf, scale)
            measurements = _observations(event, observed, terminal_mask, endpoints)
            payload = json.dumps(measurements, sort_keys=True, separators=(",", ":"), allow_nan=False)
            measurement_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            measurement_rows.extend(_measurement_csv_rows(event_id, measurements))
            event_audits.append({"event_id": event_id, "topology_id": spec["topology_id"],
                                 "fault_line_id": line_id, "trace": event["trace"], **event["audit"]})
            # Solve exactly ONCE. Delayed topology only enters the input record below.
            for condition, input_state in (("correct", true_state), ("delayed", initial)):
                sample = {
                    "schema_version": "1.0", "sample_id": f"{event_id}_{condition}", "event_id": event_id,
                    "topology_id": spec["topology_id"], "input_condition": condition,
                    "true_switch_state": true_state.tolist(), "delayed_switch_state": initial.tolist(),
                    "input_switch_state": input_state.tolist(),
                    "input_topology_mismatch": bool(np.any(true_state != input_state)),
                    "fault_line_id": line_id, "fault_type": "3ph", "fault_location": float(location),
                    "fault_r_ohm": float(rf), "fault_x_ohm": 0.0, "fault_time": None,
                    "load_scale": float(scale), "observed_buses": observed,
                    "observed_line_terminals": terminals, "measurements": measurements,
                    "measurement_type": "simulated_balanced_phasor_snapshots",
                    "measurement_source": "simulation", "measurement_sha256": measurement_hash,
                    "simulation_trace": event["trace"], "simulation_audit": event["audit"],
                }
                samples.append(sample)
                flat_rows.append({k: (json.dumps(sample[k]) if isinstance(sample[k], list) else sample[k]) for k in (
                    "sample_id", "event_id", "topology_id", "input_condition", "input_topology_mismatch",
                    "fault_line_id", "fault_type", "fault_location", "fault_r_ohm", "fault_time", "load_scale",
                    "observed_buses", "true_switch_state", "delayed_switch_state", "input_switch_state",
                    "measurement_type", "measurement_source", "measurement_sha256")})
                for key in arrays:
                    mask = bus_mask if key.startswith("v_") else terminal_mask
                    arrays[key].append(rectangular(np.where(mask, event[key], 0j)))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config_used.json", config)
    write_json(out_dir / "topologies.json", topology_rows)
    write_json(out_dir / "simulation_audit.json", event_audits)
    with (out_dir / "samples.jsonl").open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + "\n")
    write_csv(out_dir / "samples.csv", flat_rows)
    write_csv(out_dir / "measurements.csv", measurement_rows)
    line_rows = [{"line_id": int(lid), "switch_id": int(lid), "from_bus": int(row.from_bus),
                  "to_bus": int(row.to_bus), "from_bus_label": int(row.from_bus) + 1,
                  "to_bus_label": int(row.to_bus) + 1, "length_km": float(row.length_km),
                  "r_ohm": float(row.length_km * row.r_ohm_per_km / row.parallel),
                  "x_ohm": float(row.length_km * row.x_ohm_per_km / row.parallel),
                  "c_nf_per_km": float(row.c_nf_per_km), "g_us_per_km": float(row.g_us_per_km),
                  "initial_closed": bool(initial[lid])} for lid, row in base.line.iterrows()]
    write_csv(out_dir / "lines.csv", line_rows)
    write_csv(out_dir / "buses.csv", [{"bus_id": int(b), "bus_label": int(b) + 1, "vn_kv": float(r.vn_kv)}
                                     for b, r in base.bus.iterrows()])
    n = len(samples)
    packed = {k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()}
    packed.update({"bus_mask": np.broadcast_to(bus_mask, (n, N_BUS)),
                   "terminal_mask": np.broadcast_to(terminal_mask, (n, N_LINE, 2)),
                   "line_endpoints": endpoints, "bus_vn_kv": base.bus.vn_kv.to_numpy(float),
                   "line_r_ohm": np.array([r["r_ohm"] for r in line_rows]),
                   "line_x_ohm": np.array([r["x_ohm"] for r in line_rows]),
                   "line_ids": np.arange(N_LINE, dtype=np.int64), "bus_ids": np.arange(N_BUS, dtype=np.int64)})
    for key in ("sample_id", "event_id", "topology_id", "input_condition", "true_switch_state", "delayed_switch_state",
                "input_switch_state", "fault_line_id", "fault_location", "fault_r_ohm", "load_scale"):
        packed[key] = np.asarray([s[key] for s in samples])
    np.savez_compressed(out_dir / "dataset.npz", **packed)
    audit_keys = [k for k in event_audits[0] if "error_" in k]
    manifest = {
        "schema_version": "1.0", "network": "pandapower.case33bw", "n_buses": N_BUS,
        "n_physical_lines": N_LINE, "candidate_line_ids": list(range(N_LINE)),
        "n_topologies": len(specs), "n_physical_events": event_number, "n_input_samples": n,
        "observed_buses": observed, "n_voltage_sensors": len(observed),
        "voltage_bus_coverage": len(observed) / N_BUS, "n_current_terminal_sensors": len(terminals),
        "current_terminal_coverage": len(terminals) / (2 * N_LINE),
        "current_sensor_policy": config["current_sensor_policy"],
        "nominal_frequency_hz": float(base.f_hz), "frequency_dynamics_available": False,
        "fault_time_definition": None, "delay_seconds_definition": None,
        "source_s_sc_mva": config["source_s_sc_mva"], "source_rx": config["source_rx"],
        "source_parameters_are_assumptions": True,
        "solver": {"fault": "3ph", "case": "max", "use_pre_fault_voltage": True,
                   "branch_results": True, "return_all_currents": True,
                   "ip": False, "ith": False, "load_model_in_fault": "pre_fault_shunt_admittance"},
        "pre_fault_definition": "After reconfiguration; before fault; not a time series.",
        "measurement_source": "simulation", "noise_model": "none",
        "measurement_stages": list(STAGES),
        "units": {"voltage": "complex per-unit", "current": "phase RMS kA", "line_impedance": "ohm",
                  "angle": "degree", "current_direction": "from each endpoint bus INTO its physical line"},
        "tensor_encoding": "Last axis [real, imaginary]; current penultimate axis [from, to].",
        "missing_data": "Zero padding with explicit masks, never a measured zero.",
        "split_rule": "Group paired conditions by event_id; group parameter/noise relatives for scientific evaluation.",
        "audit_maxima": {k: max(e[k] for e in event_audits) for k in audit_keys},
        "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                    **{p: importlib.metadata.version(p) for p in ("pandapower", "numpy", "scipy", "pandas", "networkx")}},
        "npz_shapes": {k: list(np.shape(v)) for k, v in packed.items()},
        "files": ["dataset.npz", "samples.jsonl", "samples.csv", "measurements.csv", "lines.csv", "buses.csv",
                  "topologies.json", "simulation_audit.json", "config_used.json", "manifest.json"],
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "demo")
    args = parser.parse_args()
    manifest = run_dataset(json.loads(args.config.read_text(encoding="utf-8")), args.output)
    print(json.dumps({"output": str(args.output.resolve()), "events": manifest["n_physical_events"],
                      "samples": manifest["n_input_samples"], "audit_maxima": manifest["audit_maxima"]}, indent=2))


if __name__ == "__main__":
    main()
