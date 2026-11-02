"""Independent invariants for the 33-bus simulation core."""

import networkx as nx
import numpy as np
import pandapower.topology as ppt
import pytest

from grid33 import (
    build_network,
    reconfigure,
    simulate_event,
    split_line_for_fault,
    switch_state,
    validate_radial,
)


def assert_solver_graph_is_tree(net, buses, branches):
    """Check pandapower's graph, independently of the project's validator."""
    graph = ppt.create_nxgraph(net, respect_switches=True)
    assert graph.number_of_nodes() == buses
    assert graph.number_of_edges() == branches
    assert nx.is_tree(graph)


def test_base_network_switches_control_all_37_physical_lines():
    net = build_network()
    assert len(net.bus) == 33
    assert len(net.line) == len(net.switch) == 37
    np.testing.assert_array_equal(net.line.index, np.arange(37))
    np.testing.assert_array_equal(net.switch.index, np.arange(37))
    np.testing.assert_array_equal(net.switch.element, np.arange(37))
    np.testing.assert_array_equal(net.switch.bus, net.line.from_bus)
    assert net.line.in_service.all()
    assert (net.switch.et == "l").all()
    state = switch_state(net)
    assert state.dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(state), np.arange(32))
    np.testing.assert_array_equal(np.flatnonzero(~state), np.arange(32, 37))
    validate_radial(net)
    assert_solver_graph_is_tree(net, 33, 32)


def test_cycle_exchange_changes_two_switches_and_preserves_input():
    base = build_network()
    old = switch_state(base).copy()
    actual = reconfigure(base, close_line=32, open_line=6)
    new = switch_state(actual)
    np.testing.assert_array_equal(switch_state(base), old)
    np.testing.assert_array_equal(np.flatnonzero(new != old), [6, 32])
    assert new[32] and not new[6]
    assert int(new.sum()) == 32
    validate_radial(actual)
    assert_solver_graph_is_tree(actual, 33, 32)
    graph = ppt.create_nxgraph(actual, respect_switches=True)
    assert graph.has_edge(20, 7)
    assert not graph.has_edge(6, 7)


@pytest.mark.parametrize("line_id, closed", [(6, False), (32, True)])
def test_islands_and_cycles_are_rejected(line_id, closed):
    net = build_network()
    net.switch.at[line_id, "closed"] = closed
    with pytest.raises(ValueError):
        validate_radial(net)


def test_opening_a_line_outside_tie_cycle_is_rejected():
    base = build_network()
    before = switch_state(base).copy()
    with pytest.raises(ValueError):
        reconfigure(base, close_line=32, open_line=31)
    np.testing.assert_array_equal(switch_state(base), before)


@pytest.mark.parametrize("line_id, location", [(4, 0.3), (32, 0.5)])
def test_fault_split_preserves_physical_impedance_and_identity(line_id, location):
    original = reconfigure(build_network(), close_line=32, open_line=6)
    row = original.line.loc[line_id]
    split, trace = split_line_for_fault(original, line_id, location)
    fault_bus = trace["fault_bus_id"]
    segment_ids = trace["segment_line_ids"]
    assert trace["original_line_id"] == line_id
    assert trace["original_from_bus"] == int(row.from_bus)
    assert trace["original_to_bus"] == int(row.to_bus)
    assert trace["fault_location"] == location
    assert len(segment_ids) == len(set(segment_ids)) == 2
    assert fault_bus not in original.bus.index
    assert len(original.bus) == 33 and len(original.line) == 37
    assert original.line.at[line_id, "in_service"]
    assert not split.line.at[line_id, "in_service"]
    first, second = [split.line.loc[sid] for sid in segment_ids]
    assert (int(first.from_bus), int(first.to_bus)) == (int(row.from_bus), fault_bus)
    assert (int(second.from_bus), int(second.to_bus)) == (fault_bus, int(row.to_bus))
    assert first.in_service and second.in_service
    np.testing.assert_allclose(
        [first.length_km, second.length_km],
        row.length_km * np.array([location, 1.0 - location]),
        rtol=1e-13,
    )
    for column, trace_key in [
        ("r_ohm_per_km", "segment_r_ohm"),
        ("x_ohm_per_km", "segment_x_ohm"),
    ]:
        segment_impedances = [seg[column] * seg.length_km for seg in (first, second)]
        np.testing.assert_allclose(segment_impedances, trace[trace_key], rtol=1e-13)
        assert sum(segment_impedances) == pytest.approx(row[column] * row.length_km)
    np.testing.assert_allclose(trace["segment_lengths_km"], [first.length_km, second.length_km])
    assert_solver_graph_is_tree(split, 34, 33)


@pytest.mark.parametrize("location", [0.0, 1.0, -0.1, 1.1])
def test_fault_endpoints_and_out_of_line_positions_are_rejected(location):
    with pytest.raises(ValueError):
        split_line_for_fault(build_network(), 4, location)


def test_fault_on_open_line_is_rejected():
    with pytest.raises(ValueError):
        split_line_for_fault(build_network(), 32, 0.5)


def test_measurements_follow_true_topology_and_are_reproducible():
    base = build_network()
    actual = reconfigure(base, close_line=32, open_line=6)
    true_state = switch_state(actual).copy()
    actual_result = simulate_event(actual, fault_line_id=4, fault_location=0.5)
    repeat = simulate_event(actual, fault_line_id=4, fault_location=0.5)
    counterfactual = simulate_event(base, fault_line_id=4, fault_location=0.5)
    np.testing.assert_array_equal(switch_state(actual), true_state)
    for key, shape in [
        ("v_pre_pu", (33,)),
        ("v_fault_pu", (33,)),
        ("i_pre_ka", (37, 2)),
        ("i_fault_ka", (37, 2)),
    ]:
        assert actual_result[key].shape == shape
        assert np.iscomplexobj(actual_result[key])
        assert np.isfinite(actual_result[key]).all()
        np.testing.assert_allclose(actual_result[key], repeat[key], rtol=1e-11, atol=1e-11)
    assert actual_result["trace"]["original_line_id"] == 4
    assert np.max(np.abs(actual_result["v_fault_pu"] - counterfactual["v_fault_pu"])) > 1e-4


def test_newly_closed_tie_can_be_the_real_fault_label():
    base = build_network()
    actual = reconfigure(base, close_line=32, open_line=6)
    assert not switch_state(base)[32]
    result = simulate_event(actual, fault_line_id=32, fault_location=0.5)
    assert result["trace"]["original_line_id"] == 32
    assert result["v_fault_pu"].shape == (33,)
    assert result["i_fault_ka"].shape == (37, 2)
    assert np.isfinite(result["v_fault_pu"]).all()
    assert np.max(np.abs(result["v_fault_pu"] - result["v_pre_pu"])) > 0.01


@pytest.mark.parametrize("fault_resistance", [0.0, 0.5])
def test_exported_original_terminal_phasors_obey_fault_physics(fault_resistance):
    """Reconstruct KCL and the internal fault using only original endpoint data."""
    net = reconfigure(build_network(), close_line=32, open_line=6)
    location, load_scale, fault_line = 0.3, 0.9, 32
    result = simulate_event(
        net, fault_line_id=fault_line, fault_location=location,
        r_fault_ohm=fault_resistance, load_scale=load_scale,
    )
    vn = net.bus.vn_kv.to_numpy(float)
    voltage = result["v_fault_pu"] * vn / np.sqrt(3)
    current = result["i_fault_ka"]
    state = switch_state(net)
    kcl = np.zeros(33, dtype=complex)
    for line_id, line in net.line.iterrows():
        u, v = int(line.from_bus), int(line.to_bus)
        kcl[u] += current[line_id, 0]
        kcl[v] += current[line_id, 1]
        if not state[line_id]:
            np.testing.assert_allclose(current[line_id], 0.0, atol=1e-8)
        elif line_id != fault_line:
            z = complex(line.r_ohm_per_km, line.x_ohm_per_km) * line.length_km / line.parallel
            np.testing.assert_allclose(voltage[u] - voltage[v], z * current[line_id, 0], atol=1e-8)
            np.testing.assert_allclose(current[line_id].sum(), 0.0, atol=1e-8)
    for _, load in net.load.iterrows():
        bus = int(load.bus)
        y = complex(load.p_mw, -load.q_mvar) * load.scaling * load_scale
        y /= vn[bus] ** 2 * abs(result["v_pre_pu"][bus]) ** 2
        kcl[bus] += y * voltage[bus]
    source_bus = int(net.ext_grid.iloc[0].bus)
    np.testing.assert_allclose(np.delete(kcl, source_bus), 0.0, atol=1e-7)

    line = net.line.loc[fault_line]
    u, v = int(line.from_bus), int(line.to_bus)
    z = complex(line.r_ohm_per_km, line.x_ohm_per_km) * line.length_km / line.parallel
    vf_from = voltage[u] - location * z * current[fault_line, 0]
    vf_to = voltage[v] - (1.0 - location) * z * current[fault_line, 1]
    fault_current = current[fault_line].sum()
    np.testing.assert_allclose(vf_from, vf_to, atol=1e-8)
    np.testing.assert_allclose(vf_from, fault_resistance * fault_current, atol=1e-8)
    assert abs(fault_current) == pytest.approx(result["audit"]["fault_ikss_ka"], abs=1e-8)
    for name, value in result["audit"].items():
        assert np.isfinite(value)
        assert value > 0 if name == "fault_ikss_ka" else value < 1e-7
