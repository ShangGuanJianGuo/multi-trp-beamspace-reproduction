"""Arrival-only causal physical features and shared action codec for all controllers.
Action IDs (10 total): 0=Local_Opt, 1..3=Single-CB(nbr 0..2), 4..6=Dual-CB((0,1),(0,2),(1,2)), 7..9=CJT(nbr 0..2).
"""
import numpy as np
from phy_world_v9 import R, PROC, OWN, DATA, EPS, GAMMA, L, sq
from exchange import request, BEACON, JT_MAX_POWER, unpack

PAIR = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
MODES = np.array([0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
FIRST = np.array([0, 0, 1, 2, 0, 0, 1, 0, 1, 2], dtype=np.int64)
SECOND = np.array([0, 0, 1, 2, 1, 2, 2, 0, 1, 2], dtype=np.int64)
GLOBAL_DIM = 13
EDGE_DIM = 12   # Pure arrival-only edge features (NO leaked history!)


def causal(l):
    return l.preview if l.preview is not None else l


def extract_features(ls, lights=None):
    """Compute strictly local arrival-only features independently at each TRP.
    Returns:
      global_x : (L, 13) float32
      edge_x   : (L, 3, 12) float32
      mask     : (L, 10) bool
      nbr_ids  : (L, 3) int32 candidate neighbor TRP IDs (for local peer reliability lookup!)
    """
    global_x = np.zeros((len(ls), GLOBAL_DIM), dtype=np.float32)
    edge_x = np.zeros((len(ls), 3, EDGE_DIM), dtype=np.float32)
    mask = np.zeros((len(ls), 10), dtype=bool)
    mask[:, 0] = True
    nbr_ids = np.zeros((len(ls), 3), dtype=np.int32)

    for row, late in enumerate(ls):
        l = causal(late)
        x = l.x
        j = l.target
        if not x.on[j]:
            continue
        k = OWN[x.b, j]
        b = x.nbr[j]
        nbr_ids[row] = b
        beta = x.beta[k]
        s = l.g[j, j] * l.p[j]
        interf = x.i_ext[j] + float(l.g[j] @ l.p) - s
        D = max(0.0, 1.0 + interf - s / GAMMA)

        global_x[row] = [
            np.log1p(s), np.log1p(interf), np.log1p(D), D / (1.0 + interf),
            l.r[j] - R, x.rho[j], np.log1p(beta), x.var[k] / (beta + EPS),
            l.head, l.p[j], x.tx / 48.0, x.lead, float(x.on.sum()) / 4.0,
        ]
        ii = x.contributors[j]
        rb = x.rsrp[j]
        e = edge_x[row]
        e[:, 0] = np.log1p(ii)
        e[:, 1] = ii / (1.0 + interf)
        e[:, 2] = np.log1p(rb)
        e[:, 3] = rb / (1.0 + beta)
        e[:, 4] = x.drift[b]
        e[:, 5] = x.delay[b] / x.lead
        e[:, 6] = x.cap[b] / 48.0
        e[:, 7] = x.datatx[b] / DATA
        if lights is not None:
            for i, u in enumerate(b):
                if lights[u] >= 0:
                    head, risk, up = unpack(BEACON, int(lights[u]))
                    e[i, 8:12] = [1.0, head / 3.0, float(risk), float(up)]

        if l.r[j] >= R + 0.28:
            continue
        feasible = (x.cap[b] >= 24) & (x.tx >= 24) & (x.delay[b] + PROC <= x.lead)
        mask[row, 1:4] = feasible
        mask[row, 4:7] = feasible[PAIR].all(axis=1) & (x.tx >= 48)
        mask[row, 7:10] = feasible & (x.cap[b] >= 48) & (x.tx >= 48) & (x.datatx[b] >= DATA)

    return global_x, edge_x, mask, nbr_ids


def parameterize(x, e, actions, control):
    """Map continuous head logits (N, 3) to bounded physical fractions for wire encoding.
    Because receiver act() already runs a 5-step backoff ladder (1.0, 0.76, 0.50, 0.28, 0.12),
    CB requests span [0.76, 0.995] and CJT power spans [0.06, JT_MAX_POWER] cleanly.
    """
    actions = np.asarray(actions)
    i = np.arange(len(x))
    mode = MODES[actions]
    u = 1.0 / (1.0 + np.exp(-np.clip(control, -30.0, 30.0)))
    ret = np.zeros((len(x), 2), dtype=np.float64)
    # Single-CB fraction in [0.84, 0.995] (receiver act() already runs 5-step backoff ladder!)
    ret[mode == 1, 0] = 0.84 + 0.155 * u[mode == 1, 0]
    # CJT requested power in [0.06, JT_MAX_POWER]
    ret[mode == 3, 0] = 0.06 + (JT_MAX_POWER - 0.06) * u[mode == 3, 0]
    # Dual-CB permutation-equivariant split anchored around high-yield nulling + neural adjustment
    ii = np.expm1(e[i, FIRST[actions], 0])
    ij = np.expm1(e[i, SECOND[actions], 0])
    d = np.minimum(ii + ij, 2.0 * np.expm1(x[:, 2]))
    total = np.maximum(0.86 * (ii + ij), d) + u[:, 2] * np.maximum(0.0, (ii + ij) - np.maximum(0.86 * (ii + ij), d))
    share = 1.0 / (1.0 + np.exp(np.clip(control[:, 1] - control[:, 0], -30.0, 30.0)))
    take = np.clip(total * share, np.maximum(0.0, total - ij), ii)
    ret[mode == 2] = np.stack([take / (ii + EPS), (total - take) / (ij + EPS)], axis=1)[mode == 2]
    ret[mode == 2] = np.clip(ret[mode == 2], 0.82, 0.995)
    return ret


def build_frames(ls, actions, params, mask):
    sent = []
    for row, (late, j) in enumerate(zip(ls, actions)):
        assert mask[row, j]
        if j == 0:
            continue
        l = causal(late)
        nb = l.x.nbr[l.target]
        mode = int(MODES[j])
        sent.append(request(l, nb[FIRST[j]], mode, float(params[row, 0])))
        if mode == 2:
            sent.append(request(l, nb[SECOND[j]], mode, float(params[row, 1])))
    return sent


def extract_causal_feedback(ls, res, actions, with_receipts: bool = True):
    """Strictly causal post-slot feedback:
    1. 8-bit quantized local UE SE proxy (resolution 1/16, from serving TRP's OWN UEs only!).
    2. Optional explicitly-billed 2-bit asynchronous execution receipt per sent packet:
       0 = ok (executed), 1 = denied (LP/guard/SRS rejected), 2 = late/dropped.
       (Returns per-TRP receipt array & exact reverse-link bit count!)
    """
    proxy = np.zeros((L, 4), dtype=np.uint8)
    for b, l in enumerate(ls):
        proxy[b] = np.clip(np.rint(res.se[OWN[b]] * 16.0), 0, 255).astype(np.uint8)

    # Per-TRP packet execution outcomes (up to 2 packets per slot for Dual-CB)
    # receipt_ok[a] = fraction of packets from TRP a that actually executed (for logging/learning)
    receipts = []
    receipt_bits = np.zeros(L, dtype=np.int32)
    if with_receipts:
        for p in res.sent:
            st = res.status[p]
            code = 0 if st == "ok" else (2 if st.startswith("late") else 1)
            receipts.append((p.src, p.dst, p.bits, code))
            receipt_bits[p.src] += 2  # 2 bits on reverse link per sent control packet!
    return proxy, receipts, receipt_bits
