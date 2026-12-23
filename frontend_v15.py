"""V11-WCL Arrival-Only Causal Features, 7-Action CB Codec, Exact Floor Quantization & Unified Billing.

Key Changes A upgrades (WCL_v11_plan.md):
1. Pure 7-action CB space (0=Local, 1..3=Single-CB(nbr 0..2), 4..6=Dual-CB((0,1),(0,2),(1,2)));
   ZERO CJT actions and ZERO CJT-only features!
2. Signed interference deficit `D_signed = 1 + I - S / (2^1.5 - 1)` preserving safety margin on
   `at_risk [1.50, 1.78)` UEs!
3. Threshold-exact 8-bit UE SE quantization `np.floor(se * 16.0)`: codeword >= 24 IFF true se >= 1.5!
4. Unified action billing `action_cost_bits(act, rcpt_bits)`:
   0 (Local), 24 + rcpt_bits (Single: 25 for 1-bit primary), 2*(24 + rcpt_bits) (Dual: 50 for 1-bit).
5. Byte-identical rule-strength packet builder + exact `(origin_slot, src, dst, req_id, req_mode)`
   receipt metadata so Dual-CB's two packets are NEVER misclassified as two Single-CBs!
"""
import numpy as np
from phy_world_v15 import R, PROC, OWN, EPS, GAMMA, L
from exchange_v15 import request_cb

PAIR = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
MODES = np.array([0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
FIRST = np.array([0, 0, 1, 2, 0, 0, 1], dtype=np.int64)
SECOND = np.array([0, 0, 1, 2, 1, 2, 2], dtype=np.int64)
N_ACT = 7

# Pure CB-only causal dimensions (no CJT datatx/drift!)
GLOBAL_DIM = 14
EDGE_DIM = 8


def causal(l):
    return l.preview if l.preview is not None else l


def action_cost_bits(act: int, rcpt_bits: int = 1) -> int:
    m = int(MODES[act])
    if m == 0:
        return 0
    unit = 24 + int(rcpt_bits)
    return unit if m == 1 else 2 * unit


def action_cost_vec(rcpt_bits: int = 1) -> np.ndarray:
    unit = 24 + int(rcpt_bits)
    return np.array([0, unit, unit, unit, 2 * unit, 2 * unit, 2 * unit], dtype=np.float32)


def pair_to_action(i0: int, i1: int) -> int:
    lo, hi = (i0, i1) if i0 < i1 else (i1, i0)
    for idx in range(3):
        if PAIR[idx, 0] == lo and PAIR[idx, 1] == hi:
            return 4 + idx
    raise ValueError(f"Invalid pair ({i0}, {i1})")


def extract_features_v11(ls, target_overrides=None):
    """Compute strictly local pre-decision CB features independently at each TRP (zero fresh_r!).

    Returns:
      global_x : (L, GLOBAL_DIM) float32
      edge_x   : (L, 3, EDGE_DIM) float32
      mask     : (L, 7) bool  -- forward physical feasibility mask (cap >= 24, delay+PROC < lead, tx >= 24/48)
      nbr_ids  : (L, 3) int32
      raw_info : dict with raw physical quantities (pred_r, D_signed, S, I_tot, contributors, rho, delay_margin)
                 for exact physics-margin construction & diagnostics (all strictly pre-decision!).
    """
    n_trp = len(ls)
    global_x = np.zeros((n_trp, GLOBAL_DIM), dtype=np.float32)
    edge_x = np.zeros((n_trp, 3, EDGE_DIM), dtype=np.float32)
    mask = np.zeros((n_trp, N_ACT), dtype=bool)
    mask[:, 0] = True
    nbr_ids = np.zeros((n_trp, 3), dtype=np.int32)

    pred_r = np.zeros(n_trp, dtype=np.float32)
    d_signed_arr = np.zeros(n_trp, dtype=np.float32)
    sig_arr = np.zeros(n_trp, dtype=np.float32)
    interf_arr = np.zeros(n_trp, dtype=np.float32)
    contrib_arr = np.zeros((n_trp, 3), dtype=np.float32)
    rho_arr = np.zeros(n_trp, dtype=np.float32)
    delay_m_arr = np.zeros((n_trp, 3), dtype=np.float32)

    for row, late in enumerate(ls):
        l = causal(late)
        x = l.x
        j = l.target if (target_overrides is None or target_overrides[row] < 0) else int(target_overrides[row])
        if not x.on[j]:
            continue
        k = OWN[x.b, j]
        b = x.nbr[j]
        nbr_ids[row] = b
        beta = x.beta[k]
        s = float(l.g[j, j] * l.p[j])
        interf = float(x.i_ext[j] + float(l.g[j] @ l.p) - s)
        D_signed = float(1.0 + interf - s / GAMMA)
        D_pos = max(0.0, D_signed)
        rv = float(l.r[j])

        pred_r[row] = rv
        d_signed_arr[row] = D_signed
        sig_arr[row] = s
        interf_arr[row] = interf
        rho_arr[row] = float(x.rho[j])

        ii = x.contributors[j].astype(np.float64)
        rb = x.rsrp[j].astype(np.float64)
        contrib_arr[row] = ii
        dmargin = (x.lead - (x.delay[b] + PROC)) / max(x.lead, EPS)
        delay_m_arr[row] = dmargin

        # Signed & magnitude features keeping safety margin intact for r >= 1.5
        global_x[row] = [
            np.log1p(s),
            np.log1p(interf),
            np.arcsinh(D_signed),                # Smooth signed deficit (negative = safety margin!)
            D_signed / (1.0 + interf),           # Normalized signed deficit ratio
            np.log1p(D_pos),
            rv - R,
            abs(rv - R),
            float(x.rho[j]),
            np.sqrt(max(0.0, 1.0 - min(1.0, float(x.rho[j]) ** 2))),
            np.log1p(beta),
            float(x.var[k] / (beta + EPS)),
            float(l.head),
            float(x.tx) / 48.0,
            float(x.on.sum()) / 4.0,
        ]

        e = edge_x[row]
        i_sum = float(ii.sum()) + EPS
        e[:, 0] = np.log1p(ii)
        e[:, 1] = ii / (1.0 + interf)
        e[:, 2] = ii / i_sum
        e[:, 3] = np.log1p(rb)
        e[:, 4] = rb / (1.0 + beta)
        e[:, 5] = x.delay[b] / max(x.lead, EPS)
        e[:, 6] = dmargin
        e[:, 7] = x.cap[b] / 48.0

        if rv >= R + 0.28:
            continue
        # Strict match with exchange.py: delay + PROC < lead, cap >= 24, tx >= 24/48
        feasible = (x.cap[b] >= 24) & (x.tx >= 24) & (x.delay[b] + PROC < x.lead)
        mask[row, 1:4] = feasible
        mask[row, 4:7] = feasible[PAIR].all(axis=1) & (x.tx >= 48)

    raw_info = {
        "pred_r": pred_r,
        "D_signed": d_signed_arr,
        "S": sig_arr,
        "I_tot": interf_arr,
        "contributors": contrib_arr,
        "rho": rho_arr,
        "delay_margin": delay_m_arr,
    }
    return global_x, edge_x, mask, nbr_ids, raw_info


def rule_strength_for_action(l, act: int, f_override: float = -1.0, target_override: int = -1) -> float:
    """Deterministic rule strength function shared across all controllers (byte-exact comparability)."""
    if f_override > 0.0:
        return float(np.clip(f_override, 0.50, 0.995))
    j = l.target if target_override < 0 else int(target_override)
    ii = l.x.contributors[j]
    deficit = max(float(l.d[j]), 0.04)
    m = int(MODES[act])
    if m == 1:
        i0 = int(FIRST[act])
        return float(np.clip(2.0 * deficit / (float(ii[i0]) + EPS), 0.85, 0.995))
    elif m == 2:
        i0, i1 = int(FIRST[act]), int(SECOND[act])
        return float(np.clip(2.0 * deficit / (float(ii[i0] + ii[i1]) + EPS), 0.85, 0.995))
    return 0.0


def build_cb_frames(ls, actions, mask, f_overrides=None, req_ids=None, target_overrides=None):
    """Build byte-identical 24-bit CB wire packets for a 7-action vector."""
    sent = []
    for row, (late, act) in enumerate(zip(ls, actions)):
        act = int(act)
        assert mask[row, act], f"Illegal action {act} at TRP {row}"
        if act == 0:
            continue
        l = causal(late)
        t_ov = -1 if target_overrides is None else int(target_overrides[row])
        j = l.target if t_ov < 0 else t_ov
        nb = l.x.nbr[j]
        m = int(MODES[act])
        fov = -1.0 if f_overrides is None else float(f_overrides[row])
        f_val = rule_strength_for_action(l, act, f_override=fov, target_override=t_ov)
        rid = row if req_ids is None else int(req_ids[row])
        i0 = int(FIRST[act])
        sent.append(request_cb(l, int(nb[i0]), m, f_val, req_id=rid, target_override=t_ov))
        if m == 2:
            i1 = int(SECOND[act])
            sent.append(request_cb(l, int(nb[i1]), m, f_val, req_id=rid, target_override=t_ov))
    return sent


def quantize_se_floor_8bit(se: np.ndarray) -> np.ndarray:
    """Threshold-exact 8-bit floor quantization: codeword >= 24 strictly IFF se >= 1.5000."""
    return np.clip(np.floor(np.maximum(se, 0.0) * 16.0), 0.0, 255.0).astype(np.uint8)


def extract_causal_feedback_v11(ls, res, actions, rcpt_mode: str = "ack1"):
    """Strictly causal post-slot feedback with exact floor quantization & correlated receipt records.

    rcpt_mode:
      - 'none'     : 0 receipt bits
      - 'ack1'     : 1-bit pass/fail receipt (PRIMARY: 25 bit Single / 50 bit Dual)
      - 'status2'  : 2-bit status receipt (0=ok, 1=denied/ingress, 2=late; 26/52 bit)
      - 'quality2' : 2-bit suppression-grade receipt (0=fail, 1=low <0.30, 2=mid [0.30,0.65), 3=high >=0.65; 26/52 bit)
    """
    proxy = np.zeros((L, 4), dtype=np.uint8)
    for b in range(L):
        proxy[b] = quantize_se_floor_8bit(res.se[OWN[b]])

    rcpt_bits_per_pkt = 0 if rcpt_mode == "none" else (1 if rcpt_mode == "ack1" else 2)
    receipts = []
    receipt_bits = np.zeros(L, dtype=np.int32)

    if rcpt_bits_per_pkt > 0:
        for p in res.sent:
            st = res.status[p]
            act_src = int(actions[p.src])
            req_mode = int(MODES[act_src]) if act_src > 0 else 1
            if st == "ok":
                status_code = 0
                eh = float(res.eta_hat.get(p, 0.0))
                grade = 1 + int(eh >= 0.30) + int(eh >= 0.65)
            else:
                status_code = 2 if st.startswith("late") else 1
                grade = 0
            # Record tuple: (src, dst, req_id, req_mode, status_code, grade)
            receipts.append((p.src, p.dst, p.req_id, req_mode, status_code, grade))
            receipt_bits[p.src] += rcpt_bits_per_pkt
    return proxy, receipts, receipt_bits
