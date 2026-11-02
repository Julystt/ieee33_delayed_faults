"""IEEE 33-bus switching and three-phase fault simulation (pandapower 3.2.1).

Only this module solves the physical network. Delayed topology is never passed
to simulate_event when constructing a paired observation. IDs are zero based.
"""
from copy import deepcopy

import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.shortcircuit as sc
from pandapower.topology import create_nxgraph

N_BUS = 33
N_LINE = 37


def phasor(magnitude, angle_degree):
    return np.asarray(magnitude) * np.exp(1j * np.deg2rad(angle_degree))


def switch_state(net):
    """Return physical line switch states, ordered by original line ID 0..36."""
    return net.switch.loc[np.arange(N_LINE), "closed"].to_numpy(dtype=bool)


def active_line_ids(net):
    opened = set(net.switch.loc[(net.switch.et == "l") & ~net.switch.closed, "element"])
    return [int(i) for i in net.line.index if net.line.at[i, "in_service"] and i not in opened]


def validate_radial(net):
    """Validate the graph pandapower sees, including the actual switch states."""
    graph = create_nxgraph(net, respect_switches=True, include_out_of_service=False)
    expected = set(net.bus.index[net.bus.in_service])
    if set(graph.nodes) != expected or not nx.is_tree(graph):
        raise ValueError("The energized network must be connected and radial; island/cycle rejected.")
    sources = net.ext_grid.loc[net.ext_grid.in_service, "bus"].tolist()
    if len(sources) != 1 or sources[0] not in graph:
        raise ValueError("This minimal model requires exactly one connected external grid.")
    return {"n_buses": graph.number_of_nodes(), "n_active_lines": graph.number_of_edges(),
            "connected": True, "radial": True}


def build_network(source_s_sc_mva=500.0, source_rx=0.1):
    """Keep case33bw impedances/loads; explicitly assume the upstream SC source."""
    if not np.isfinite(source_s_sc_mva) or source_s_sc_mva <= 0:
        raise ValueError("source_s_sc_mva must be finite and positive.")
    if not np.isfinite(source_rx) or source_rx < 0:
        raise ValueError("source_rx must be finite and nonnegative.")
    net = pn.case33bw()
    if len(net.bus) != N_BUS or len(net.line) != N_LINE or len(net.switch):
        raise RuntimeError("Unexpected case33bw structure; use the pinned pandapower release.")
    # In this case the five ties start as in_service=False. Merely closing a
    # newly created switch would NOT energize those lines without this conversion.
    initial = net.line.in_service.to_numpy(dtype=bool).copy()
    net.line["in_service"] = True
    for lid, row in net.line.iterrows():
        pp.create_switch(net, bus=int(row.from_bus), element=int(lid), et="l",
                         closed=bool(initial[lid]), index=int(lid), name=f"SW_L{lid:02d}")
    net.ext_grid["s_sc_max_mva"] = float(source_s_sc_mva)
    net.ext_grid["rx_max"] = float(source_rx)
    # We use only case='max'; no unneeded zero-sequence or minimum-SC data.
    if not np.allclose(net.line[["c_nf_per_km", "g_us_per_km"]], 0):
        raise ValueError("The physical checks below assume zero line shunt admittance.")
    validate_radial(net)
    return net


def reconfigure(base, close_line, open_line):
    """Close a tie and open an edge on its unique cycle, on a fresh network."""
    validate_radial(base)
    state = switch_state(base)
    if close_line not in range(N_LINE) or open_line not in range(N_LINE):
        raise ValueError("Unknown original line ID.")
    if state[close_line] or not state[open_line]:
        raise ValueError("The closing line must be open and the opening line must be closed.")
    graph = nx.Graph(create_nxgraph(base, respect_switches=True))
    tie = base.line.loc[close_line]
    path = nx.shortest_path(graph, int(tie.from_bus), int(tie.to_bus))
    path_edges = {frozenset((u, v)) for u, v in zip(path[:-1], path[1:])}
    cut = base.line.loc[open_line]
    if frozenset((int(cut.from_bus), int(cut.to_bus))) not in path_edges:
        raise ValueError("Opening line is not on the tie's unique cycle.")
    net = deepcopy(base)
    net.switch.at[close_line, "closed"] = True
    net.switch.at[open_line, "closed"] = False
    validate_radial(net)
    return net


def split_line_for_fault(net, line_id, location):
    """Insert a computational bus, retaining the original line ID as the label.

    location is measured from the ORIGINAL from_bus, irrespective of power flow.
    The original line is disabled in this internal solver network only.
    """
    if line_id not in range(N_LINE) or not switch_state(net)[line_id]:
        raise ValueError("A fault must be applied to an energized original physical line.")
    if not net.line.at[line_id, "in_service"]:
        raise ValueError("The fault line is not in service.")
    if not np.isfinite(location) or not 0 < location < 1:
        raise ValueError("fault_location must be strictly between 0 and 1.")
    result = deepcopy(net)
    row = result.line.loc[line_id].copy()
    u, v = int(row.from_bus), int(row.to_bus)
    fb = int(pp.create_bus(result, vn_kv=float(result.bus.at[u, "vn_kv"]), name="INTERNAL_FAULT_BUS"))
    result.line.at[line_id, "in_service"] = False
    segment_ids = []
    for a, b, fraction in ((u, fb, location), (fb, v, 1 - location)):
        segment_ids.append(int(pp.create_line_from_parameters(
            result, from_bus=a, to_bus=b, length_km=float(row.length_km) * fraction,
            r_ohm_per_km=float(row.r_ohm_per_km), x_ohm_per_km=float(row.x_ohm_per_km),
            c_nf_per_km=float(row.c_nf_per_km), g_us_per_km=float(row.g_us_per_km),
            max_i_ka=float(row.max_i_ka), parallel=int(row.parallel), df=float(row.df),
            name=f"INTERNAL_L{line_id}_segment{len(segment_ids)}")))
    segments = result.line.loc[segment_ids]
    trace = {
        "original_line_id": int(line_id), "original_from_bus": u, "original_to_bus": v,
        "fault_bus_id": fb, "fault_location": float(location), "segment_line_ids": segment_ids,
        "segment_lengths_km": segments.length_km.astype(float).tolist(),
        "segment_r_ohm": (segments.length_km * segments.r_ohm_per_km / segments.parallel).tolist(),
        "segment_x_ohm": (segments.length_km * segments.x_ohm_per_km / segments.parallel).tolist(),
    }
    validate_radial(result)
    return result, trace


def _terminal_map(trace):
    mapping = [[(i, "from"), (i, "to")] for i in range(N_LINE)]
    left, right = trace["segment_line_ids"]
    mapping[trace["original_line_id"]] = [(left, "from"), (right, "to")]
    return mapping


def _pre_fault_current(net, v_pre, trace):
    currents = np.empty((N_LINE, 2), dtype=complex)
    for lid, ends in enumerate(_terminal_map(trace)):
        for side, (segment_id, terminal) in enumerate(ends):
            row = net.res_line.loc[segment_id]
            bus = int(net.line.at[segment_id, f"{terminal}_bus"])
            v_phase_kv = v_pre[bus] * float(net.bus.at[bus, "vn_kv"]) / np.sqrt(3)
            s_mva = complex(row[f"p_{terminal}_mw"], row[f"q_{terminal}_mvar"])
            # Three-phase complex power S=3*V_phase*conj(I); current in kA.
            currents[lid, side] = np.conj(s_mva / (3 * v_phase_kv))
    return currents


def _extract_and_check_sc(net, v_pre, trace, r_fault_ohm):
    """Read PUBLIC branch result columns for this one simultaneous fault only."""
    fault_bus = trace["fault_bus_id"]
    branch = net.res_line_sc.xs(fault_bus, level="bus")
    voltage = np.full(len(net.bus), np.nan + 1j * np.nan, dtype=complex)
    kcl = np.zeros(len(net.bus), dtype=complex)
    duplicate_errors, kvl_errors = [], []
    vn = net.bus.vn_kv.to_numpy(float)
    for lid in active_line_ids(net):
        line, row = net.line.loc[lid], branch.loc[lid]
        end_v, end_i = [], []
        for terminal in ("from", "to"):
            bus = int(line[f"{terminal}_bus"])
            v = phasor(row[f"vm_{terminal}_pu"], row[f"va_{terminal}_degree"]).item()
            i = phasor(row[f"ikss_{terminal}_ka"], row[f"ikss_{terminal}_degree"]).item()
            if not np.isfinite(v) or not np.isfinite(i):
                raise RuntimeError("Nonfinite short-circuit result at an energized terminal.")
            if np.isfinite(voltage[bus]):
                duplicate_errors.append(abs(v - voltage[bus]))
            voltage[bus] = v
            kcl[bus] += i
            end_v.append(v * vn[bus] / np.sqrt(3))
            end_i.append(i)
        z = complex(line.r_ohm_per_km, line.x_ohm_per_km) * line.length_km / line.parallel
        kvl_errors.append(abs(end_v[0] - end_v[1] - z * end_i[0]))
    if not np.isfinite(voltage).all():
        raise RuntimeError("Not every original bus and fault bus was reconstructed.")
    # Type C represents loads as shunt admittances computed at the pre-fault point.
    for _, load in net.load.loc[net.load.in_service].iterrows():
        bus = int(load.bus)
        y = complex(load.p_mw, -load.q_mvar) * load.scaling / (vn[bus] ** 2 * abs(v_pre[bus]) ** 2)
        kcl[bus] += y * voltage[bus] * vn[bus] / np.sqrt(3)
    source_bus = int(net.ext_grid.iloc[0].bus)
    ordinary = [b for b in net.bus.index if b not in (source_bus, fault_bus)]
    fault_current = -kcl[fault_bus]
    result_ikss = float(net.res_bus_sc.at[fault_bus, "ikss_ka"])
    audit = {
        "max_shared_bus_voltage_error_pu": float(max(duplicate_errors, default=0)),
        "max_segment_kvl_error_kv": float(max(kvl_errors, default=0)),
        "max_non_source_non_fault_kcl_error_ka": float(np.max(np.abs(kcl[ordinary]))),
        "fault_current_sum_error_ka": float(abs(abs(fault_current) - result_ikss)),
        "fault_impedance_error_kv": float(abs(voltage[fault_bus] * vn[fault_bus] / np.sqrt(3)
                                             - r_fault_ohm * fault_current)),
        "fault_ikss_ka": result_ikss,
    }
    for key, value in audit.items():
        if key != "fault_ikss_ka" and value > 1e-7:
            raise RuntimeError(f"Physical consistency check failed: {key}={value}")
    currents = np.empty((N_LINE, 2), dtype=complex)
    for lid, ends in enumerate(_terminal_map(trace)):
        for side, (segment_id, terminal) in enumerate(ends):
            row = branch.loc[segment_id]
            currents[lid, side] = phasor(row[f"ikss_{terminal}_ka"], row[f"ikss_{terminal}_degree"])
    if not np.isfinite(currents).all():
        raise RuntimeError("Nonfinite current in physical line endpoint mapping.")
    return voltage[:N_BUS], currents, audit


def simulate_event(true_net, fault_line_id, fault_location=0.5, r_fault_ohm=0.0, load_scale=1.0):
    """Compute one physical event on true_net; return clean full-state audit data.

    Neither fault time nor a time waveform is modeled. The input net is unmodified.
    There are no stochastic/noise placeholders. Observation masking is done later.
    """
    if not np.isfinite(r_fault_ohm) or r_fault_ohm < 0:
        raise ValueError("r_fault_ohm must be finite and nonnegative.")
    if not np.isfinite(load_scale) or load_scale <= 0:
        raise ValueError("load_scale must be finite and positive.")
    validate_radial(true_net)
    net, trace = split_line_for_fault(true_net, fault_line_id, fault_location)
    net.load["scaling"] *= load_scale
    # The PF MUST run after splitting, on precisely the network used for Type C.
    pp.runpp(net, algorithm="nr", calculate_voltage_angles=True, numba=False,
             tolerance_mva=1e-10, max_iteration=50)
    if not net.converged:
        raise RuntimeError("Pre-fault power flow did not converge.")
    v_pre = phasor(net.res_bus.vm_pu.to_numpy(float), net.res_bus.va_degree.to_numpy(float))
    i_pre = _pre_fault_current(net, v_pre, trace)
    sc.calc_sc(net, bus=trace["fault_bus_id"], fault="3ph", case="max",
               r_fault_ohm=float(r_fault_ohm), x_fault_ohm=0.0,
               use_pre_fault_voltage=True, branch_results=True,
               return_all_currents=True, check_connectivity=True,
               topology="radial", inverse_y=True, ip=False, ith=False)
    v_fault, i_fault, audit = _extract_and_check_sc(net, v_pre, trace, r_fault_ohm)
    if not np.isfinite(v_pre).all() or not np.isfinite(i_pre).all():
        raise RuntimeError("Nonfinite pre-fault result.")
    return {"v_pre_pu": v_pre[:N_BUS].copy(), "v_fault_pu": v_fault,
            "i_pre_ka": i_pre, "i_fault_ka": i_fault, "trace": trace, "audit": audit}

