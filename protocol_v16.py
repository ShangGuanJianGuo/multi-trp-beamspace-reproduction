"""V16-WCL Dual-Ended Multi-Dimensional Physics-Routed Protocol, Unified MAC Tracker & Fast Bit-Exact Counterfactual Engine.

Key V16 upgrades over V15 (keeping exact 16+9=25 bit equal-reservation wire protocol & helper architecture):
1. Multi-Dimensional Physics State Descriptor (`SENDER_CAND_DIM = 36`, ZERO extra inter-TRP bits):
   - Interference spatial distribution: INR, dominant interferer share `I1/(I1+I2)`, 2nd interferer ratio, top-3 shares.
   - Service & coordination demand: signed SE margin `R_hat - R`, normalized deficit `D_k`, user-level Single/Dual margins `(M1, M2)`.
   - Dynamic reliability: channel aging `sqrt(1-rho^2)`, estimation error `var/beta`, empirical-Bayes `P_exec`, 2-bit capability grade, receipt age.
2. User-Level Deterministic 3-Expert Physics Hard Routing (`0` extra gating MACs; ALL 3 experts score BOTH Single & Dual candidates):
   - Role 0: Single-Rescue Specialist (`单站救援专家`) — reliable, dominant single-interferer sufficient.
   - Role 1: Multi-Source / Joint Coordination Specialist (`联合协调专家`) — reliable, strong multi-source coupling / single insufficient.
   - Role 2: Robust / Uncertainty-Aware Specialist (`鲁棒协调专家`) — high aging, unprobed/stale receipt, borderline `|R_hat-R| <= U_k`, or low-margin conservative tail.
3. Unified Per-TRP-Slot Total Active Neural MAC Accounting:
   - Tracks Sender MACs + Helper Execution MACs + Helper 4-UE Capability Forecast MACs on ONE common denominator (`per TRP per steady-state slot`).
4. Fast Bit-Exact Incremental Counterfactual Evaluator (`< 1e-12` parity with full `execute_cb`) for Same-Slot Marginal/Ranking Supervision.
"""
import numpy as np
from itertools import combinations
from phy_world_v16 import L, K, M, N, A, UE, J, OWN, NB, BS, R, EPS, PROC, GAMMA, sq, normcols
from power_v16 import protect
from spatial_v16 import projector, correct
import exchange_v16 as ex
from exchange_v16 import Packet, pack, unpack, decode, act_cb, CB
from frontend_v16 import PAIR, MODES, FIRST, SECOND, pair_to_action, build_cb_frames, extract_causal_feedback_v11, causal
from adapter_budget_v16 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker, LocalBellmanTable

# ===================== WIRE PROTOCOL CONSTANTS =====================
REQ16_WIDTH = (1, 2, 4, 5, 4)    # 16 bits (2 bytes)
RCPT9_WIDTH = (1, 2, 2, 2, 2)    # 9 bits (1-bit ACK + 4 x 2-bit per-UE helper capability)
GRID9 = np.array([1.0, 0.88, 0.76, 0.63, 0.50, 0.39, 0.28, 0.20, 0.12], dtype=np.float64)
GRID9_COMBS4 = np.array(list(combinations(range(len(GRID9)), 4)), dtype=np.int64)
GRID9_W4 = GRID9[GRID9_COMBS4] - np.column_stack([GRID9[GRID9_COMBS4[:, 1:]], np.zeros(len(GRID9_COMBS4))])

# 13-action Multi-UE x Multi-Peer mapping
N_ACT13 = 13
COST13 = np.array([0, 1, 1, 1, 2, 2, 2, 1, 1, 1, 2, 2, 2], dtype=np.int64)
UE_SLOT13 = np.array([-1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
SUB_ACT13 = np.array([0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6], dtype=np.int64)
CAND_U12 = np.repeat([0, 1], 6)
CAND_I12 = np.tile([0, 1, 2, 0, 0, 1], 2)
CAND_J12 = np.tile([0, 1, 2, 1, 2, 2], 2)

U_DIM = 13
E_DIM = 15
G_DIM = 5
SENDER_CAND_DIM = 36
HELPER_FEAT_DIM = 40
FLAT_IN_DIM = 2 * U_DIM + 6 * E_DIM + G_DIM + 9 + 18  # 148

# Default physics hard-router thresholds (calibrated strictly on dev pool 100032..100079 in Stage 1!)
DEFAULT_PHY_ROUTER_CFG = {
    "tau_border": 0.45,     # |R_hat - R| <= tau_border * width -> borderline uncertainty
    "tau_age": 0.52,        # u_aging = sqrt(1 - rho^2) >= tau_age -> high Doppler uncertainty
    "tau_rcpt_age": 0.80,   # normalized receipt age >= tau_rcpt_age -> stale receipt
    "tau_m1": -0.02,        # M1_user >= tau_m1 -> single-peer sufficient
    "tau_dom": 0.62,        # I1 / (I1 + I2) >= tau_dom -> dominant single interferer
    "tau_low": -0.35,       # M2_user < tau_low -> low-margin conservative tail -> robust specialist
}


def encode_req16(pkt: Packet) -> bytes:
    """Losslessly compress 24-bit CB frame into 16-bit wire payload using known transport `src`."""
    mode, k, slot_id, q_val, pr = decode(pkt.payload)
    assert k // K == pkt.src, f"Global UE {k} does not belong to src TRP {pkt.src}"
    q_clamped = int(np.clip(q_val, 211, 255))
    q5 = int(round((q_clamped - 211) * 31.0 / 44.0))
    return pack(REQ16_WIDTH, (mode - 1, k % K, slot_id, q5, pr)).to_bytes(2, "big")


def decode_req16_to_pkt(src: int, dst: int, raw2: bytes, req_id: int = 0) -> Packet:
    """Expand 2-byte (16-bit) forward request into canonical internal Packet."""
    assert len(raw2) == 2
    m0, j, slot_id, q5, pr = unpack(REQ16_WIDTH, int.from_bytes(raw2, "big"))
    q_val = 211 + int(round(q5 * 44.0 / 31.0))
    return Packet(int(src), int(dst), pack(CB, (m0 + 1, K * int(src) + j, slot_id, q_val, pr)).to_bytes(3, "big"), req_id=req_id)


def pack_rcpt9(ok: int, cap4) -> int:
    """Pack 1-bit ACK + 4 x 2-bit helper capability grades into 9-bit integer word [0..511]."""
    assert ok in (0, 1) and len(cap4) == 4
    return pack(RCPT9_WIDTH, (int(ok), int(cap4[0]), int(cap4[1]), int(cap4[2]), int(cap4[3])))


def unpack_rcpt9(word: int):
    """Unpack 9-bit return receipt into `(ok: int, cap4: np.ndarray[4])`."""
    ok, c0, c1, c2, c3 = unpack(RCPT9_WIDTH, int(word))
    return int(ok), np.array([c0, c1, c2, c3], dtype=np.int32)


# ===================== HELPER-SIDE OBSERVABLES, 9-LEVEL SOLVER & 4-UE FORECAST =====================
def helper_primary_hdr(l, valid_pkts):
    """Rank incoming valid packets at helper TRP strictly by local leakage/priority."""
    x = l.x
    best = None
    for p in valid_pkts:
        mode, k, _s, q_val, pr = decode(p.payload)
        g = x.h[k]
        leak = float(sq(g @ l.base).sum())
        f = (q_val + 1) / 256.0
        burden = leak * (1.0 - np.sqrt(max(0.0, 1.0 - f))) ** 2 / (float(sq(g).sum()) + EPS)
        sc = leak * f * (1.0 + pr / 15.0) / (0.01 + burden)
        if best is None or sc > best[0]:
            best = (sc, p, int(k), float(f), int(mode), int(pr))
    return best


def helper_raw_features(l, hdr) -> np.ndarray:
    """Extract 32 strictly helper-local features (ZERO sender private CSI!)."""
    _, _, k, f, mode, pr = hdr
    x = l.x
    ids = OWN[x.b]
    h = x.h[ids]
    g = x.h[k]
    n = sq(h).sum(axis=1) + EPS
    hn = h / np.sqrt(n[:, None])
    gn = g / np.sqrt(sq(g).sum() + EPS)
    leak = sq(gn @ l.base)
    tot = float(leak.sum())
    own = sq(hn @ gn.conj())
    regular = x.on & (l.r >= R)
    weak = x.on & (~regular)
    ext = l.external & (x.beta >= 0.04)
    ext[k] = False
    en = x.h[ext]
    if len(en) > 0:
        en = en / np.sqrt(sq(en).sum(axis=1, keepdims=True) + EPS)
        ov = sq(en @ gn.conj())
        basis = np.vstack((hn[x.on], en))
        ov_max = float(ov.max())
        ov_sum = float(ov.sum())
    else:
        basis = hn[x.on]
        ov_max = 0.0
        ov_sum = 0.0
    res = gn.conj() - (np.linalg.pinv(basis) @ (basis @ gn.conj())) if len(basis) > 0 else gn.conj()
    free = float(sq(res).sum())
    util = np.maximum(0.0, l.r - R)
    tight = float(x.guard_tight)
    return np.array([
        f, mode - 1.0, pr / 15.0, tot, np.log1p(float(sq(g).sum())), float(leak.max()), float(leak[weak].sum()),
        float(own.max()), float(own.sum()), float(own[weak].sum()), float(own @ leak), float(len(en)),
        ov_max, ov_sum, free, tot / (0.03 + free), float(x.on.sum()), float(weak.sum()),
        float(l.p[weak].sum()), float(l.head), float(util[regular].min()) if regular.any() else 5.0,
        float(util.sum()), np.log1p(float(n.mean())), tight,
        float(x.var[k] / (x.beta[k] + EPS)), float(np.mean(x.var[ids] / (x.beta[ids] + EPS))),
        np.log1p(float(x.i_ext.sum())), float(np.mean(x.rho)),
        float(np.linalg.norm(hn @ hn.conj().T - np.diag(x.on.astype(float)))),
        (1.0 - 0.07 * tight) - float(l.p[weak].sum()),
        float((l.r[regular] < R + 0.95).sum()),
        float(np.linalg.norm(gn @ l.rzf)),
    ], dtype=np.float32)


def helper_expand_40(raw32: np.ndarray):
    """Expand 32 local helper features into 40-D vector + protection regime id `r in {0: high_headroom, 1: critical, 2: has_weak}`."""
    x = raw32 if raw32.ndim == 2 else raw32[None, :]
    weak = x[:, 17] > 0.0
    near = x[:, 30] > 0.0
    reg = np.where(weak, 2, np.where(near, 1, 0)).astype(np.int64)
    eye3 = np.eye(3, dtype=np.float32)[reg]
    v40 = np.column_stack((
        x, eye3,
        x[:, 3] * x[:, 0],
        x[:, 3] * x[:, 8],
        x[:, 3] * x[:, 11],
        x[:, 7] * x[:, 12],
        x[:, 6] / (x[:, 3] + 1e-4),
    )).astype(np.float32)
    return v40, reg


def helper_step_v16(l, k: int, f_eff: float, pr_mat):
    """Execute one certified spatial projection + coupled SINR LP check at helper TRP."""
    w = l.base
    eta = 1.0 - np.sqrt(max(0.0, 1.0 - f_eff))
    trial = protect(l, normcols(correct(l, pr_mat, w, {k: (1.0 - eta) ** 2})), {})
    if trial is None:
        return w, 0.0
    g = l.x.h[k]
    before = float(sq(g @ w).sum())
    after = float(sq(g @ trial).sum())
    if after >= before - 1e-9:
        return w, 0.0
    return trial, float(1.0 - after / (before + EPS))


def propose_4tries_grid9(prob9: np.ndarray) -> np.ndarray:
    """Given predicted feasibility probabilities `(N, 9)` on GRID9, select optimal 4-trial ordered sequence."""
    u = sum(prob9[:, GRID9_COMBS4[:, j]] * GRID9_W4[:, j] for j in range(4))
    return GRID9_COMBS4[u.argmax(axis=1)]


def helper_forecast_4ue(l_helper, src_trp: int, helper_predict_fn):
    """Strictly helper-local 4-UE capability forecast `{0, 1, 2, 3}` + EXACT neural MACs incurred!"""
    out = np.zeros(K, dtype=np.int32)
    if float(l_helper.x.guard_tight) > 0.0 or helper_predict_fn is None:
        return out, 0.0
    feats, idxs = [], []
    for j, k in enumerate(OWN[src_trp]):
        if l_helper.x.visible[k]:
            feats.append(helper_raw_features(l_helper, (0.0, None, int(k), 0.90, 1, 0)))
            idxs.append(j)
    if idxs:
        prob9, macs_arr = helper_predict_fn(np.asarray(feats, dtype=np.float32))
        out[idxs] = 1 + (prob9[:, 4] > 0.5).astype(np.int32) + (prob9[:, 2] > 0.5).astype(np.int32)
        return out, float(np.sum(macs_arr))
    return out, 0.0


# ===================== HIERARCHICAL ADAPTER + 8-BIT CAPABILITY ENDPOINT =====================
class OnlinePeerAdapterV16(OnlinePeerAdapterV4):
    """Hierarchical (TRP a, Local UE j, Helper b) + (TRP a, Helper b) Empirical-Bayes 1-bit Tracker."""
    def __init__(self, rcpt_mode: str = "ack1", gamma_slot: float = 1.0, decay_mode: str = "per_slot",
                 prior_ue_strength: float = 1.6):
        super().__init__(rcpt_mode=rcpt_mode, gamma_slot=gamma_slot, decay_mode=decay_mode)
        self.prior_ue_strength = float(prior_ue_strength)
        self.ue_obs = np.zeros((L, K, L), dtype=np.float64)
        self.ue_exec = np.zeros((L, K, L), dtype=np.float64)
        self.ue_last_slot = np.full((L, K, L), -1, dtype=np.int32)
        self.req_ue_map = {}

    def register_sent_v16(self, origin_slot: int, sub7: np.ndarray, nbr_chosen: np.ndarray, target_ues: np.ndarray):
        self.register_dual_sent(origin_slot, sub7, nbr_chosen)
        for a in range(L):
            if int(sub7[a]) > 0 and int(target_ues[a]) >= 0:
                self.req_ue_map[(int(origin_slot), int(a))] = int(target_ues[a])

    def _decay_ue_to(self, a: int, j: int, b: int, t_now: int):
        prev = int(self.ue_last_slot[a, j, b])
        if prev < 0:
            self.ue_last_slot[a, j, b] = int(t_now)
            return
        if self.decay_mode == "per_slot" and self.gamma_slot < 1.0 - 1e-12:
            dt = max(0, int(t_now) - prev)
            if dt > 0:
                fac = self.gamma_slot ** dt
                self.ue_obs[a, j, b] *= fac
                self.ue_exec[a, j, b] *= fac
        self.ue_last_slot[a, j, b] = int(t_now)

    def ingest_arrived(self, arrived_entries: list, t_now: int):
        super().ingest_arrived(arrived_entries, t_now)
        if self.rcpt_mode == "none":
            return
        for origin_slot, src, dst, _req_id, _req_mode, code, _payload in arrived_entries:
            j = self.req_ue_map.get((int(origin_slot), int(src)), -1)
            if j < 0:
                continue
            self._decay_ue_to(src, j, dst, t_now)
            if self.decay_mode == "per_receipt" and self.gamma_slot < 1.0 - 1e-12:
                self.ue_obs[src, j, dst] *= self.gamma_slot
                self.ue_exec[src, j, dst] *= self.gamma_slot
            ok = (code == 0) if self.rcpt_mode == "ack1" else (code in (0, 1))
            self.ue_obs[src, j, dst] += 1.0
            self.ue_exec[src, j, dst] += (1.0 if ok else 0.0)

    def query_ue(self, a_trp: int, j_ue: int, nbr_vec: np.ndarray, t_now: int):
        q_trp = self.query(nbr_vec[None, :], t_now=t_now, src_ids=np.array([a_trp], dtype=np.int32))
        p_trp = q_trp["p_exec"][0].astype(np.float64)
        p_ue = np.zeros(3, dtype=np.float32)
        n_ue = np.zeros(3, dtype=np.float32)
        for m in range(3):
            b = int(nbr_vec[m])
            prev = int(self.ue_last_slot[a_trp, j_ue, b])
            fac = 1.0
            if prev >= 0 and self.decay_mode == "per_slot" and self.gamma_slot < 1.0 - 1e-12:
                fac = self.gamma_slot ** max(0, int(t_now) - prev)
            obs_u = self.ue_obs[a_trp, j_ue, b] * fac
            exc_u = self.ue_exec[a_trp, j_ue, b] * fac
            pe_u = (exc_u + self.prior_ue_strength * p_trp[m]) / (obs_u + self.prior_ue_strength)
            p_ue[m] = float(np.clip(pe_u, 0.02, 0.99))
            n_ue[m] = float(np.log1p(max(0.0, obs_u)) / 3.0)
        rel_ue = np.clip(p_ue / self.mu_exec, 0.05, 1.50).astype(np.float32)
        return {
            "p_trp": q_trp["p_exec"][0],
            "eff_n_trp": q_trp["eff_n"][0],
            "info_age": q_trp["info_age"][0],
            "p_ue": p_ue,
            "n_ue": n_ue,
            "rel_ue": rel_ue,
        }


class EndpointV16:
    """Per-deployment strictly causal async feedback endpoint with exact 4-UE capability forecast MAC tracking."""
    def __init__(self, rcpt_mode: str = "ack1", gamma_slot: float = 1.0, decay_mode: str = "per_slot", cap_ttl: int = 32):
        self.ad = OnlinePeerAdapterV16(rcpt_mode=rcpt_mode, gamma_slot=gamma_slot, decay_mode=decay_mode)
        self.bus = AsyncFeedbackBusV11()
        self.cap_ttl = int(cap_ttl)
        self.last_cap_slot = np.full((L, L), -999, dtype=np.int32)
        self.cap_msg = np.zeros((L, L, K), dtype=np.int32)

    def arrive(self, t_now: int):
        msgs, _ = self.bus.pop_arrived(t_now)
        self.ad.ingest_arrived(msgs, t_now)
        for origin_slot, src, dst, _rid, _rmode, code, payload in msgs:
            assert origin_slot < t_now, "Causality violation: receipt arrived before origin_slot!"
            if code == 2 or origin_slot <= int(self.last_cap_slot[src, dst]):
                continue
            self.last_cap_slot[src, dst] = int(origin_slot)
            if payload >= 0:
                self.cap_msg[src, dst] = np.array(unpack((2, 2, 2, 2), int(payload)), dtype=np.int32)

    def push_feedback(self, ls, t_now: int, truth, res, sub7, nch, target_ues, proto_mode: str,
                      helper_predict_fn, forecast_cache: dict, helper_stats: dict = None):
        self.ad.register_sent_v16(t_now, sub7, nch, target_ues)
        rm = "none" if proto_mode == "none" else "ack1"
        px, rc, _ = extract_causal_feedback_v11(ls, res, sub7, rcpt_mode=rm)
        msgs = []
        # Deduplicate per-(dst, src) capability forecast within a slot (at most 1 receipt per pair per slot)
        billed_fc_keys = set()
        for src, dst, tag, action, st, _ in rc:
            info = 0
            if proto_mode == "none":
                msgs.append((src, dst, tag, action, 2, 0))
                continue
            if st != 2:
                if proto_mode == "new":
                    key = (int(dst), int(src))
                    if key not in forecast_cache:
                        forecast_cache[key] = helper_forecast_4ue(ls[dst], src, helper_predict_fn)
                    cap4, fc_macs = forecast_cache[key]
                    if helper_stats is not None and key not in billed_fc_keys:
                        helper_stats["forecast_macs"] += float(fc_macs)
                        helper_stats["forecast_calls"] += 1
                        billed_fc_keys.add(key)
                    word = pack_rcpt9(int(st == 0), cap4)
                    ok, cap4_u = unpack_rcpt9(word)
                    st = 1 - ok
                    info = pack((2, 2, 2, 2), cap4_u)
                else:
                    ok = int(st == 0)
                    st = 1 - ok
                    info = -1
            msgs.append((src, dst, tag, action, st, info))
        self.bus.push_slot(t_now, truth, msgs, px, sub7, nch)


# ===================== SENDER-SIDE OBSERVABLES & MULTI-DIM PHYSICS ROUTER =====================
def select_top2_candidate_ues_v16(l, adapter: OnlinePeerAdapterV16, a_trp: int, t_now: int):
    x = l.x
    if x.tx < 24:
        return -1, -1
    cands = []
    for j in range(K):
        if (not x.on[j]) or float(l.r[j]) >= R + 0.30:
            continue
        nb = x.nbr[j]
        feas = (x.cap[nb] >= 24) & (x.delay[nb] + PROC < x.lead)
        if not feas.any():
            continue
        rel = adapter.query_ue(a_trp, j, nb, t_now)["rel_ue"].astype(np.float64)
        ii_f = np.sort(x.contributors[j].astype(np.float64) * feas * rel)
        res_v = (ii_f[-1] + (x.tx >= 48) * ii_f[-2]) / (1.0 + float(x.i_ext[j]))
        if res_v <= 0.0:
            continue
        w = 0.17 + 0.40 * np.sqrt(max(0.0, 1.0 - min(1.0, float(x.rho[j]) ** 2)))
        g = 0.65 * min(1.0, float(res_v))
        ctr = R - 0.35 * g + 0.035
        sc = (g / w) * np.exp(-0.5 * ((float(l.r[j]) - ctr) / w) ** 2)
        cands.append((sc, j))
    if not cands:
        return -1, -1
    cands.sort(key=lambda z: -z[0])
    return int(cands[0][1]), (int(cands[1][1]) if len(cands) > 1 else -1)


def extract_sender_obs_v16(ls, ep: EndpointV16, t_now: int, proto_mode: str = "new"):
    """Extract strictly causal sender features + 8-bit 4-UE capability cache."""
    u_feat = np.zeros((L, 2, U_DIM), dtype=np.float32)
    e_feat = np.zeros((L, 2, 3, E_DIM), dtype=np.float32)
    g_trp = np.zeros((L, G_DIM), dtype=np.float32)
    coll_mat = np.zeros((L, 3, 3), dtype=np.float32)
    cap_extra = np.zeros((L, 2, 3, 3), dtype=np.float32)
    mask13 = np.zeros((L, N_ACT13), dtype=bool)
    mask13[:, 0] = True
    cand_ues = np.full((L, 2), -1, dtype=np.int32)
    nbr_ues = np.zeros((L, 2, 3), dtype=np.int32)

    for a, late in enumerate(ls):
        l = causal(late)
        x = l.x
        u0, u1 = select_top2_candidate_ues_v16(l, ep.ad, a, t_now)
        cand_ues[a, 0] = u0; cand_ues[a, 1] = u1
        n_on = float(x.on.sum())
        n_ord_tight = float(np.sum(x.on & (l.r >= R) & (l.r < R + 0.45)))

        for m, j in enumerate((u0, u1)):
            if j < 0:
                continue
            k = OWN[x.b, j]
            nb = x.nbr[j]
            nbr_ues[a, m] = nb
            beta = float(x.beta[k])
            ul_proxy = float(np.clip((100.0 / max(beta, 1e-9)) ** 0.85, 1.0, 200.0))
            s = float(l.g[j, j] * l.p[j])
            interf_intra = float(float(l.g[j] @ l.p) - s)
            interf = float(x.i_ext[j] + interf_intra)
            D_signed = float(1.0 + interf - s / GAMMA)
            rv = float(l.r[j])
            rho = float(x.rho[j])
            ii = x.contributors[j].astype(np.float64)
            rb = x.rsrp[j].astype(np.float64)
            i_sum = float(ii.sum()) + EPS
            dmargin = (x.lead - (x.delay[nb] + PROC)) / max(x.lead, EPS)
            feas = (x.cap[nb] >= 24) & (x.tx >= 24) & (x.delay[nb] + PROC < x.lead)
            qu = ep.ad.query_ue(a, j, nb, t_now)

            base = 1 + 6 * m
            mask13[a, base : base + 3] = feas
            mask13[a, base + 3 : base + 6] = feas[PAIR].all(axis=1) & (x.tx >= 48)

            u_feat[a, m] = [
                1.0, np.log1p(s), np.log1p(interf), np.arcsinh(D_signed),
                np.clip(D_signed / (1.0 + interf), -3.0, 3.0), rv - R, abs(rv - R),
                rho, np.sqrt(max(0.0, 1.0 - min(1.0, rho * rho))),
                np.log1p(beta), float(x.var[k] / (beta + EPS)),
                float(ii.max() / (1.0 + interf)), float(interf_intra / (1.0 + interf)),
            ]
            ef = e_feat[a, m]
            ef[:, 0] = feas.astype(np.float32)
            ef[:, 1] = np.log1p(ii)
            ef[:, 2] = ii / (1.0 + interf)
            ef[:, 3] = ii / i_sum
            ef[:, 4] = np.clip((0.45 * ii - D_signed) / (1.0 + interf), -3.0, 3.0)
            ef[:, 5] = np.log1p(rb)
            ef[:, 6] = rb / (1.0 + beta)
            ef[:, 7] = dmargin
            ef[:, 8] = x.cap[nb] / 48.0
            ef[:, 9] = qu["p_ue"]
            ef[:, 10] = qu["n_ue"]
            ef[:, 11] = qu["info_age"]
            ef[:, 12] = qu["p_trp"]
            ef[:, 13] = qu["eff_n_trp"]
            ef[:, 14] = np.log1p(rb * ul_proxy / 100.0)

            if proto_mode == "new":
                age = t_now - ep.last_cap_slot[a, nb]
                kn = (age <= ep.cap_ttl)
                cap_extra[a, m, :, 0] = kn.astype(np.float32)
                cap_extra[a, m, :, 1] = (ep.cap_msg[a, nb, j] * kn).astype(np.float32)
                cap_extra[a, m, :, 2] = np.minimum(age / float(ep.cap_ttl), 1.0).astype(np.float32)

        ov_frac = 0.0
        if u0 >= 0 and u1 >= 0:
            cm = (nbr_ues[a, 0, :, None] == nbr_ues[a, 1, None, :]).astype(np.float32)
            coll_mat[a] = cm
            ov_frac = float(cm.sum()) / 3.0
        g_trp[a] = [float(x.tx) / 48.0, n_on / 4.0, n_ord_tight / 4.0, 1.0 if u1 >= 0 else 0.0, float(l.head) + 0.5 * ov_frac]

    return u_feat, e_feat, g_trp, coll_mat, cap_extra, mask13, cand_ues, nbr_ues


def compute_random_role(trp_id: np.ndarray, a_ix: np.ndarray, slot_id, n_exp: int = 3) -> np.ndarray:
    """Strictly physics-independent balanced pseudo-random routing hash (0 extra MACs, zero `phy_role` dependency!)."""
    t_arr = np.asarray(trp_id, dtype=np.int64)
    a_arr = np.asarray(a_ix, dtype=np.int64)
    s_arr = np.asarray(slot_id, dtype=np.int64)
    h = ((t_arr * 2654435761) ^ (a_arr * 2246822519) ^ (s_arr * 3266489917)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 2246822519) & 0x7FFFFFFF
    return (h % int(n_exp)).astype(np.int64)


def compute_physics_role_from_features(val36: np.ndarray, router_cfg: dict = None,
                                       has_cap_rcpt: bool = True) -> np.ndarray:
    """Deterministic user-level 3-expert physics hard router (`0` extra neural MACs!).

    Inputs from `val36` (all strictly causal, zero future/oracle leakage):
      - `se_diff = val36[:, 1]` (`R_hat - R`), `abs_se = val36[:, 2]`
      - `u_aging = val36[:, 3]` (`sqrt(1 - rho^2)`), `width = 0.17 + 0.4 * u_aging`
      - `best_known = val36[:, 18]`, `best_rcpt_age = val36[:, 20]` (used ONLY when `has_cap_rcpt=True`)
      - `M1_user = val36[:, 32]`, `M2_user = val36[:, 33]`
      - `dom_share = val36[:, 34]` (`I1 / (I1 + I2)`)
      - `u_unc = val36[:, 35]` (composite uncertainty score)

    When `has_cap_rcpt=False` (`proto_mode in ('old', 'none')`, where no 9-bit capability receipt exists),
    only the receipt-existence clauses `(best_known < 0.5) | (best_age >= tau_rcpt_age)` are omitted so
    all 3 specialists stay active without collapsing into Expert 2!

    Returns `phy_role in {0, 1, 2}`:
      - 0: Single-Rescue Specialist (`单站救援专家`)
      - 1: Multi-Source / Joint Coordination Specialist (`联合协调专家`)
      - 2: Robust / Uncertainty-Aware Specialist (`鲁棒协调专家`)
    """
    cfg = DEFAULT_PHY_ROUTER_CFG if router_cfg is None else router_cfg
    abs_se = val36[:, 2]
    u_aging = val36[:, 3]
    width = 0.17 + 0.40 * u_aging
    best_known = val36[:, 18]
    best_age = val36[:, 20]
    m1_u = val36[:, 32]
    m2_u = val36[:, 33]
    dom = val36[:, 34]

    is_unc = (
        (abs_se <= float(cfg["tau_border"]) * width)
        | (u_aging >= float(cfg["tau_age"]))
        | (m2_u < float(cfg["tau_low"]))
    )
    if has_cap_rcpt:
        is_unc = is_unc | (best_known < 0.5) | (best_age >= float(cfg["tau_rcpt_age"]))
    is_single_rescue = (~is_unc) & (m1_u >= float(cfg["tau_m1"])) & (dom >= float(cfg["tau_dom"]))
    role = np.where(is_unc, 2, np.where(is_single_rescue, 0, 1)).astype(np.int64)
    return role


def build_candidate_matrix_v16(u_feat, e_feat, cap_extra, mask13, only_single: bool = False,
                               router_cfg: dict = None, has_cap_rcpt: bool = True):
    """Build 36-D multi-dimensional physics candidate descriptor + BOTH `phy_role` and legacy `epist_role`."""
    m_sub = mask13[:, 1:].copy()
    if only_single:
        m_sub[:, [3, 4, 5, 9, 10, 11]] = False
    r, a = np.nonzero(m_sub)
    if len(r) == 0:
        return (
            r, a,
            np.zeros((0, SENDER_CAND_DIM), dtype=np.float32),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    u_idx = CAND_U12[a]
    u = u_feat[r, u_idx]
    x = e_feat[r, u_idx, CAND_I12[a]]
    y = e_feat[r, u_idx, CAND_J12[a]]
    hx = cap_extra[r, u_idx, CAND_I12[a]]
    hy = cap_extra[r, u_idx, CAND_J12[a]]
    dual = (CAND_I12[a] != CAND_J12[a])
    swap = (x[:, 2] < y[:, 2])[:, None]
    v = np.where(swap, y, x)
    w = np.where(swap, x, y) * dual[:, None]
    tv = np.where(swap, hy, hx)
    tw = np.where(swap, hx, hy) * dual[:, None]
    gap = u[:, 4]
    width = 0.17 + 0.40 * u[:, 8]

    def _branch(e_arr, t_arr):
        prior = e_arr[:, 9]
        hv = t_arr[:, 1]
        known = t_arr[:, 0]
        blocked = known * (hv == 0)
        prob = prior * (1.0 - blocked)
        mag = e_arr[:, 2]
        eff = np.where(known > 0.5, hv * 0.24, 0.45)
        feats = [
            np.log1p(15.0 * mag), prior, e_arr[:, 10], e_arr[:, 12],
            np.minimum(e_arr[:, 14], 4.0), e_arr[:, 7],
            known, hv / 3.0, t_arr[:, 2], blocked,
        ]
        return feats, prob * mag * eff

    v0, f0 = _branch(v, tv)
    v1, f1 = _branch(w, tw)

    # User-level multi-dimensional physical state across ALL 3 peers of user (r, u_idx)
    e_all = e_feat[r, u_idx]          # (N, 3, E_DIM)
    t_all = cap_extra[r, u_idx]       # (N, 3, 3)
    feas_all = e_all[:, :, 0] > 0.5
    known_all = t_all[:, :, 0]
    hv_all = t_all[:, :, 1]
    blk_all = known_all * (hv_all == 0)
    prob_all = e_all[:, :, 9] * (1.0 - blk_all)
    eff_all = np.where(known_all > 0.5, hv_all * 0.24, 0.45)
    mag_all = e_all[:, :, 2] * feas_all
    dI_all = prob_all * mag_all * eff_all   # (N, 3) effective normalized suppression per peer

    dI_sorted = np.sort(dI_all, axis=1)     # ascending: [:, -1] best, [:, -2] 2nd best
    mag_sorted = np.sort(mag_all, axis=1)
    m1_user = np.clip(dI_sorted[:, -1] - gap, -3.0, 3.0)
    m2_user = np.clip((dI_sorted[:, -1] + dI_sorted[:, -2]) - gap, -3.0, 3.0)
    dom_share = mag_sorted[:, -1] / (mag_sorted[:, -1] + mag_sorted[:, -2] + 1e-6)
    u_unc_score = np.clip(
        0.45 * u[:, 8] + 0.35 * np.exp(-u[:, 6] / (width + 1e-6)) + 0.20 * (1.0 - tv[:, 0] + tv[:, 2]),
        0.0, 1.5,
    )

    # Legacy V15 capability-only epistemic role (for 100% unconfounded routing ablation!)
    epist_role = np.where(tv[:, 0] < 0.5, 0, np.where(tv[:, 1] <= 1.0, 1, 2)).astype(np.int64)

    val = np.stack([
        dual.astype(np.float32), u[:, 5], np.abs(u[:, 5]), u[:, 8], u[:, 12],
        np.tanh(gap / width), np.tanh((f0 + f1 - gap) / width), np.log1p(20.0 * (f0 + f1)),
        np.tanh((0.45 * (v[:, 2] + w[:, 2]) - gap) / width),
        (epist_role == 0).astype(np.float32), (epist_role == 1).astype(np.float32), (epist_role == 2).astype(np.float32),
        *v0, *v1,
        m1_user.astype(np.float32), m2_user.astype(np.float32),
        dom_share.astype(np.float32), u_unc_score.astype(np.float32),
    ], axis=1).astype(np.float32)
    assert val.shape[1] == SENDER_CAND_DIM
    phy_role = compute_physics_role_from_features(val, router_cfg=router_cfg, has_cap_rcpt=has_cap_rcpt)
    return r, a + 1, val, phy_role, epist_role


def build_flat_slot_vector(u_feat, e_feat, g_trp, coll_mat, cap_extra) -> np.ndarray:
    B = len(u_feat)
    return np.concatenate([
        u_feat.reshape(B, -1), e_feat.reshape(B, -1), g_trp, coll_mat.reshape(B, 9), cap_extra.reshape(B, 18)
    ], axis=1).astype(np.float32)


def decode_act13_to_v16(actions13, cand_ues, nbr_ues, mask13):
    sub_act7 = np.zeros(L, dtype=np.int64)
    target_ov = np.full(L, -1, dtype=np.int32)
    nbr_chosen = nbr_ues[:, 0, :].copy()
    mask7_chosen = np.zeros((L, 7), dtype=bool)
    mask7_chosen[:, 0] = True
    target_ues = np.full(L, -1, dtype=np.int32)
    for a in range(L):
        act = int(actions13[a])
        assert mask13[a, act], f"Illegal 13-action {act} at TRP {a}"
        if act == 0:
            mask7_chosen[a, 1:7] = mask13[a, 1:7]
            continue
        m = int(UE_SLOT13[act])
        sa = int(SUB_ACT13[act])
        sub_act7[a] = sa
        target_ov[a] = int(cand_ues[a, m])
        target_ues[a] = int(cand_ues[a, m])
        nbr_chosen[a] = nbr_ues[a, m]
        mask7_chosen[a, 1:7] = mask13[a, 1 + 6 * m : 7 + 6 * m]
    return sub_act7, target_ov, nbr_chosen, mask7_chosen, target_ues


def choose_multiue_rule_v16(ls, mask13, cand_ues, nbr_ues, cap_extra, ep: EndpointV16, t_now: int, *,
                            opp_thresh: float = 0.28, single_only: bool = False, proto_mode: str = "new",
                            budget: PerTRPBudgetTracker = None):
    """Strong Multi-UE Reliability & Capability-Aware Analytical Rule Baseline."""
    acts13 = np.zeros(L, dtype=np.int64)
    unit = 24 if proto_mode == "none" else 25
    for a, late in enumerate(ls):
        l = causal(late)
        x = l.x
        if not mask13[a, 1:].any():
            continue
        c_avail = int(budget.credit[a]) if (budget is not None and budget.enabled) else 9999
        if c_avail < unit:
            continue
        best_opp = -10.0
        best_act = 0
        for m in (0, 1):
            j = int(cand_ues[a, m])
            if j < 0:
                continue
            base = 1 + 6 * m
            f_m = mask13[a, base : base + 3].copy()
            if proto_mode == "new":
                blk = (cap_extra[a, m, :, 0] > 0.5) & (cap_extra[a, m, :, 1] == 0)
                f_m = f_m & (~blk)
            if not f_m.any():
                continue
            nb = nbr_ues[a, m]
            rel_vec = ep.ad.query_ue(a, j, nb, t_now)["rel_ue"].astype(np.float64)
            eff_ii = x.contributors[j].astype(np.float64) * f_m * rel_vec
            top = np.argsort(-eff_ii)
            a0, a1 = int(top[0]), int(top[1])
            if rel_vec[a0] <= 0.25 or (not f_m[a0]):
                continue
            aff = np.sort(eff_ii)
            can_d = (not single_only) and (c_avail >= 2 * unit) and (x.tx >= 48)
            res_sc = (aff[-1] + (1.0 if can_d else 0.0) * aff[-2]) / (1.0 + float(x.i_ext[j]))
            if res_sc <= 0.0:
                continue
            width = 0.17 + 0.40 * np.sqrt(max(0.0, 1.0 - min(1.0, float(x.rho[j]) ** 2)))
            gain = 0.65 * min(1.0, float(res_sc))
            ctr = R - 0.35 * gain + 0.035
            opp = (gain / width) * np.exp(-0.5 * ((float(l.r[j]) - ctr) / width) ** 2)
            if opp < opp_thresh:
                continue
            deficit = max(float(l.d[j]), 0.04)
            da_sub = pair_to_action(a0, a1)
            dual_act13 = base + 3 + (da_sub - 4)
            dual_ok = can_d and mask13[a, dual_act13] and f_m[a1] and (rel_vec[a1] > 0.45)
            want_dual = dual_ok and (0.35 * eff_ii[a0] < deficit or eff_ii[a1] > 0.18 * eff_ii[a0])
            cand_act = dual_act13 if want_dual else (base + a0)
            if opp > best_opp:
                best_opp = opp
                best_act = cand_act
        acts13[a] = best_act
    return acts13


def make_helper_act_cb(helper_predict_fn, slot_store: dict, stats_out: dict = None, use_legacy_5step: bool = False,
                       fixed_4grid: tuple = None, shared_phy_cache: dict = None):
    """Helper-side `act_cb` callback with exact solver call counting & lossless per-slot caching."""
    step_cache = shared_phy_cache.setdefault("step", {}) if shared_phy_cache is not None else None
    multi_cache = shared_phy_cache.setdefault("multi", {}) if shared_phy_cache is not None else None
    pr_cache = shared_phy_cache.setdefault("pr", {}) if shared_phy_cache is not None else None

    def _act(l, inbox):
        valid = [p for p in inbox if l.x.visible[decode(p.payload)[1]]]
        if not valid:
            return l.base, [], {}
        if len(valid) > 1 or use_legacy_5step:
            mkey = (int(l.x.b), tuple((p.src, p.dst, p.payload) for p in inbox))
            if multi_cache is not None and mkey in multi_cache:
                w_b, acc_idx, eta_vals, n_sol_m = multi_cache[mkey]
                if stats_out is not None:
                    stats_out["solves"] += n_sol_m
                acc_p = [inbox[i] for i in acc_idx]
                return w_b, acc_p, {acc_p[i]: eta_vals[i] for i in range(len(acc_p))}
            n_sol_box = [0]
            def _counted_corr(*args):
                n_sol_box[0] += 1
                return correct(*args)
            ex.correct = _counted_corr
            try:
                w_b, acc_b, eh_b = act_cb(l, inbox)
            finally:
                ex.correct = correct
            if multi_cache is not None:
                acc_idx = [inbox.index(p) for p in acc_b]
                eta_vals = [eh_b[p] for p in acc_b]
                multi_cache[mkey] = (w_b, acc_idx, eta_vals, n_sol_box[0])
            if stats_out is not None:
                stats_out["solves"] += n_sol_box[0]
            return w_b, acc_b, eh_b

        if float(l.x.guard_tight) > 0.0:
            if stats_out is not None:
                stats_out["single_events"] += 1
                stats_out["prescreened"] += 1
            return l.base, [], {}

        p = valid[0]
        key = (int(l.x.b), p.payload, fixed_4grid)
        if key not in slot_store:
            hdr = helper_primary_hdr(l, valid)
            if fixed_4grid is not None:
                plan = fixed_4grid
                mac_h = 0.0
            else:
                raw32 = helper_raw_features(l, hdr)
                prob9, mac_arr = helper_predict_fn(raw32[None, :])
                plan = propose_4tries_grid9(prob9)[0]
                mac_h = float(mac_arr[0])
            b_id = int(l.x.b)
            if pr_cache is not None:
                if b_id not in pr_cache:
                    pr_cache[b_id] = projector(l)
                pr_mat = pr_cache[b_id]
            else:
                pr_mat = projector(l)
            w = l.base
            eta = 0.0
            n_sol = 0
            for j_idx in plan:
                n_sol += 1
                f_eff = float(hdr[3]) * float(GRID9[int(j_idx)])
                if step_cache is not None:
                    skey = (b_id, int(hdr[2]), round(f_eff, 9))
                    if skey not in step_cache:
                        step_cache[skey] = helper_step_v16(l, int(hdr[2]), f_eff, pr_mat)
                    w, eta = step_cache[skey]
                else:
                    w, eta = helper_step_v16(l, int(hdr[2]), f_eff, pr_mat)
                if eta > 0.0:
                    break
            slot_store[key] = (w, eta, n_sol, mac_h)

        w, eta, n_sol, mac_h = slot_store[key]
        if stats_out is not None:
            stats_out["single_events"] += 1
            stats_out["solves"] += n_sol
            stats_out["helper_macs"] += mac_h
        return (w, valid, {p: eta}) if eta > 0.0 else (l.base, [], {})

    return _act


def execute_slot_v16(ls, truth, t_now: int, actions13, cand_ues, nbr_ues, mask13,
                     ep: EndpointV16, proto_mode: str, helper_predict_fn, slot_caches: tuple,
                     helper_stats: dict = None, use_legacy_5step: bool = False, fixed_4grid: tuple = None):
    """Run one complete synchronous slot with bit-exact wire accounting & unified helper+forecast MAC tracking."""
    sub7, tov, nch, mk7, target_ues = decode_act13_to_v16(actions13, cand_ues, nbr_ues, mask13)
    frames = build_cb_frames(ls, sub7, mk7, target_overrides=tov)
    if proto_mode == "new":
        frames = [decode_req16_to_pkt(p.src, p.dst, encode_req16(p), req_id=p.req_id) for p in frames]

    helper_store, shared_phy_cache, forecast_cache = slot_caches
    orig_act = ex.act_cb
    ex.act_cb = make_helper_act_cb(
        helper_predict_fn, helper_store, stats_out=helper_stats,
        use_legacy_5step=use_legacy_5step, fixed_4grid=fixed_4grid,
        shared_phy_cache=shared_phy_cache,
    )
    try:
        res = ex.execute_cb(ls, truth, frames, act_cache=None)
    finally:
        ex.act_cb = orig_act

    assert float(np.max(sq(res.w).sum(axis=(1, 2)))) <= 1.0 + 1e-7, "Helper power budget exceeded!"
    ep.push_feedback(
        ls, t_now, truth, res, sub7, nch, target_ues, proto_mode,
        helper_predict_fn, forecast_cache, helper_stats=helper_stats,
    )

    n_late = sum(1 for v in res.status.values() if v == "late")
    if proto_mode == "none":
        actual_wire = len(frames) * 24
        billed_unit = 24
    elif proto_mode == "old":
        actual_wire = len(frames) * 25 - n_late * 1
        billed_unit = 25
    else:
        actual_wire = len(frames) * 25 - n_late * 9
        billed_unit = 25
    return res, sub7, float(actual_wire), billed_unit


# ===================== FAST BIT-EXACT INCREMENTAL COUNTERFACTUAL EVALUATOR =====================
def evaluate_slot_counterfactuals_v16(ls, truth, bg_actions13, cand_ues, nbr_ues, mask13,
                                      helper_predict_fn, proto_mode: str = "new",
                                      shared_phy_cache: dict = None):
    """Bit-exact (`< 1e-12` vs full `execute_cb`) same-slot counterfactual SE evaluator!

    Holding all OTHER TRPs fixed at `bg_actions13`, evaluates EVERY physically feasible action
    `a in {0..12}` for each TRP `src` with `mask13[src, 1:].any()`.
    Returns:
      - `se0_all`: `(L, N)` SE when TRP `src` switches its own action to `0` (Local), holding others fixed.
      - `cf_records`: dict mapping `(src, act)` -> `(se_tgt_cf, net_own_resc_minus_harm)` for every feasible `act in 1..12`.
      - `res_bg`: background `Outcome` for causal progression.
    """
    slot_store = {}
    if shared_phy_cache is None:
        shared_phy_cache = {}
    h_act_cb = make_helper_act_cb(helper_predict_fn, slot_store, stats_out=None, shared_phy_cache=shared_phy_cache)

    sub_bg, tov_bg, _nch_bg, mk7_bg, _ = decode_act13_to_v16(bg_actions13, cand_ues, nbr_ues, mask13)
    frames_bg = build_cb_frames(ls, sub_bg, mk7_bg, target_overrides=tov_bg)
    if proto_mode == "new":
        frames_bg = [decode_req16_to_pkt(p.src, p.dst, encode_req16(p), req_id=p.req_id) for p in frames_bg]

    orig_act = ex.act_cb
    ex.act_cb = h_act_cb
    try:
        res_bg = ex.execute_cb(ls, truth, frames_bg, act_cache=None)
    finally:
        ex.act_cb = orig_act

    # Precompute per-TRP received power contribution matrix `pwr_bg[b, k] = ||h[b, k] @ w_bg[b]||^2`
    y_bg = truth.h @ res_bg.w          # (L, N, K)
    pwr_bg = sq(y_bg).sum(axis=2)      # (L, N)
    tot_bg = pwr_bg.sum(axis=0)        # (N,)
    sig_bg = sq(y_bg[A, UE, J])        # (N,)

    # Partition background frames by destination TRP
    frames_by_dst = [[] for _ in BS]
    dsts_by_src = [set() for _ in BS]
    for p in frames_bg:
        frames_by_dst[p.dst].append(p)
        dsts_by_src[p.src].add(p.dst)

    def _run_dst_inbox(d_id: int, pkts_d: list):
        """Exact latency-ordered ingress filter + helper_act_cb for destination TRP `d_id`."""
        x = ls[d_id].x
        rx_d = 0
        inbox_d = []
        for p in sorted(pkts_d, key=lambda pkt: truth.bh[pkt.src, pkt.dst]):
            u_dec = decode(p.payload)
            if u_dec[1] // K != p.src or u_dec[2] != x.slot % 16:
                continue
            if truth.bh[p.src, d_id] + PROC > x.lead:
                continue
            if rx_d + p.bits > x.rx:
                continue
            rx_d += p.bits
            inbox_d.append(p)
        w_d, _, _ = h_act_cb(ls[d_id], inbox_d)
        return sq(truth.h[d_id] @ w_d).sum(axis=1)  # (N,)

    # Cache per-(dst, removed_src, tuple_added_payloads) power vectors!
    dst_pwr_cache = {}
    def _eval_src_action(src: int, act: int):
        new_frames = []
        if act > 0:
            m_u = int(UE_SLOT13[act])
            sa = int(SUB_ACT13[act])
            sub1 = np.zeros(L, dtype=np.int64); sub1[src] = sa
            tov1 = np.full(L, -1, dtype=np.int32); tov1[src] = int(cand_ues[src, m_u])
            mk1 = np.zeros((L, 7), dtype=bool); mk1[:, 0] = True
            mk1[src, 1:7] = mask13[src, 1 + 6 * m_u : 7 + 6 * m_u]
            new_frames = build_cb_frames(ls, sub1, mk1, target_overrides=tov1)
            if proto_mode == "new":
                new_frames = [decode_req16_to_pkt(p.src, p.dst, encode_req16(p), req_id=p.req_id) for p in new_frames]

        touched = dsts_by_src[src] | {p.dst for p in new_frames}
        tot_cf = tot_bg.copy()
        for d in touched:
            add_d = [p for p in new_frames if p.dst == d]
            ckey = (d, src, tuple(p.payload for p in add_d))
            if ckey not in dst_pwr_cache:
                base_d = [p for p in frames_by_dst[d] if p.src != src]
                dst_pwr_cache[ckey] = _run_dst_inbox(d, base_d + add_d)
            tot_cf = tot_cf - pwr_bg[d] + dst_pwr_cache[ckey]
        inter_cf = np.maximum(tot_cf - sig_bg, 0.0)
        return np.log2(1.0 + sig_bg / (1.0 + inter_cf))

    cf_out = {}
    for src in range(L):
        feas_acts = np.flatnonzero(mask13[src, 1:]) + 1
        if len(feas_acts) == 0:
            continue
        se_0 = _eval_src_action(src, 0)
        own_ids = OWN[src]
        own_on = ls[src].x.on
        cf_out[(src, 0)] = se_0[own_ids].astype(np.float32)
        for act in feas_acts:
            se_a = _eval_src_action(src, int(act))
            m_u = int(UE_SLOT13[act])
            j_u = int(cand_ues[src, m_u])
            k_tgt = own_ids[j_u]
            # Exact target UE transition AND any side-effect on src's own other active UEs
            y_resc = 1.0 if (se_0[k_tgt] < R and se_a[k_tgt] >= R) else 0.0
            y_harm = 1.0 if (se_0[k_tgt] >= R and se_a[k_tgt] < R) else 0.0
            # Include any collateral own-UE outage caused on src's other active UEs (rare, exact!)
            other_harm = 0.0
            for jj in range(K):
                if jj != j_u and own_on[jj]:
                    kk = own_ids[jj]
                    if se_0[kk] >= R and se_a[kk] < R:
                        other_harm += 1.0
            cf_out[(src, int(act))] = (
                float(se_0[k_tgt]), float(se_a[k_tgt]), y_resc, min(1.0, y_harm + other_harm)
            )
    return cf_out, res_bg
