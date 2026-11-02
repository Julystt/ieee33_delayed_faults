"""Pure NumPy GNN interface. Audit/true-topology fields never enter features."""
import numpy as np


NODE_FEATURES = ["v_pre_re_pu", "v_pre_im_pu", "v_fault_re_pu", "v_fault_im_pu", "voltage_observed"]
EDGE_FEATURES = ["r_ohm", "x_ohm", "input_closed", "i_pre_re_ka", "i_pre_im_ka",
                 "i_fault_re_ka", "i_fault_im_ka", "terminal_current_observed"]


def graph_arrays(data, index):
    """Return one graph; 37 physical candidates remain even if an input edge is open.

    edge_index contains 74 directed physical edges. active_edge_index contains
    64 directed energized edges under the INPUT topology. Choose deliberately:
    plain GCN can use active_edge_index, while an edge-aware model can use all
    physical edges plus input_closed. Neither option knows the true switch state.
    """
    endpoints = data["line_endpoints"]
    n_lines = len(endpoints)
    x = np.concatenate((data["v_pre_pu"][index], data["v_fault_pu"][index],
                        data["bus_mask"][index, :, None]), axis=1).astype(np.float32)
    edge_index = np.concatenate((endpoints.T, endpoints[:, ::-1].T), axis=1)
    edge_attr = []
    for side in (0, 1):
        edge_attr.append(np.column_stack((
            data["line_r_ohm"], data["line_x_ohm"], data["input_switch_state"][index],
            data["i_pre_ka"][index, :, side], data["i_fault_ka"][index, :, side],
            data["terminal_mask"][index, :, side])))
    edge_attr = np.concatenate(edge_attr, axis=0).astype(np.float32)
    active = np.tile(data["input_switch_state"][index], 2)
    return {"x": x, "edge_index": edge_index.astype(np.int64), "edge_attr": edge_attr,
            "active_edge_index": edge_index[:, active].astype(np.int64),
            "active_edge_attr": edge_attr[active], "candidate_edge_index": endpoints.T.copy(),
            "edge_line_id": np.tile(np.arange(n_lines, dtype=np.int64), 2),
            "y": int(data["fault_line_id"][index]), "sample_id": str(data["sample_id"][index]),
            "event_id": str(data["event_id"][index])}


def load_graph(path, index=0):
    with np.load(path, allow_pickle=False) as data:
        return graph_arrays(data, index)
