"""Measurement-only terminal consistency residuals; no ground-truth access."""
import numpy as np


def terminal_residuals(data, index, stage="pre"):
    """Return (complex current residuals in kA, availability mask), shape (37,2).

    For an assumed CLOSED healthy line: I_end - (V_end - V_other)/Z.
    For an assumed OPEN line: I_end (zero shunt case33bw only).
    Closed-line checks require both endpoint voltages and the endpoint current.
    Open-line checks require that endpoint current only. Missing data are masked.

    With stage='fault', the original fault line itself violates the healthy-line
    equation. This residual is NOT an automatic topology-error classifier or a
    safe candidate filter. Fault-aware models must introduce a fault injection.
    """
    if stage not in ("pre", "fault"):
        raise ValueError("stage must be pre or fault.")
    v = data[f"v_{stage}_pu"][index]
    v = (v[:, 0] + 1j * v[:, 1]) * data["bus_vn_kv"] / np.sqrt(3)
    cur = data[f"i_{stage}_ka"][index]
    cur = cur[..., 0] + 1j * cur[..., 1]
    endpoints, observed = data["line_endpoints"], data["bus_mask"][index]
    state, terminal_mask = data["input_switch_state"][index], data["terminal_mask"][index]
    z = data["line_r_ohm"] + 1j * data["line_x_ohm"]
    residual = np.zeros_like(cur)
    valid = np.zeros_like(terminal_mask, dtype=bool)
    for lid, (u, vbus) in enumerate(endpoints):
        for side in (0, 1):
            if not terminal_mask[lid, side]:
                continue
            if not state[lid]:
                valid[lid, side] = True
                residual[lid, side] = cur[lid, side]
            elif observed[u] and observed[vbus]:
                valid[lid, side] = True
                predicted = (v[u] - v[vbus]) / z[lid]
                residual[lid, side] = cur[lid, side] - (predicted if side == 0 else -predicted)
    return residual, valid
