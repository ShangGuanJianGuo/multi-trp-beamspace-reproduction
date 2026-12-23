"""V15-WCL Equal-Budget Dual-Ended Wire Protocol (16-bit Request + 9-bit 4-UE Capability Receipt = 25 bits),
Helper-Side Local Observables & 9-Level Suppression Solver, and Sender-Side 13-Action Multi-UE Features.

Strictly causal information boundaries:
- Forward request: 16 bits = (mode:1, local_ue:2, slot_mod16:4, strength_q5:5, priority:4) -> 2 bytes.
- Return receipt:  9 bits  = (ack:1, helper_cap_ue0:2, helper_cap_ue1:2, helper_cap_ue2:2, helper_cap_ue3:2).
- Reserved per-request budget: 16 + 9 = 25 bits (Single) / 50 bits (Dual), IDENTICAL to legacy 24 + 1 = 25 bits!
  When a forward request times out (late), no return receipt is transmitted: actual wire cost is 16 bits (vs 24 bits legacy).
- Helper 8-bit 4-UE capability forecast uses ONLY helper's own local refreshed CSI & protection state (ZERO sender CSI!).
"""
import numpy as np
from itertools import combinations
from phy_world_v15 import L, K, M, OWN, R, EPS, PROC, GAMMA, sq, normcols
from power_v15 import protect
from spatial_v15 import projector, correct
import exchange_v15 as ex
from exchange_v15 import Packet, pack, unpack, decode, act_cb, CB
from frontend_v15 import PAIR, MODES, FIRST, SECOND, pair_to_action, build_cb_frames, extract_causal_feedback_v11, causal
from adapter_budget_v15 import AsyncFeedbackBusV11, OnlinePeerAdapterV4, PerTRPBudgetTracker, LocalBellmanTable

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
SENDER_CAND_DIM = 32
HELPER_FEAT_DIM = 40
FLAT_IN_DIM = 2 * U_DIM + 6 * E_DIM + G_DIM + 9 + 18  # 130 + 18 capability slots = 148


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
    """Pack 1-bit ACK + 4x2-bit helper capability grades into a 9-bit integer."""
    c0, c1, c2, c3 = [int(np.clip(v, 0, 3)) for v in cap4]
    return pack(RCPT9_WIDTH, (int(ok != 0), c0, c1, c2, c3))


def unpack_rcpt9(word: int):
    ok, c0, c1, c2, c3 = unpack(RCPT9_WIDTH, int(word))
    return int(ok), np.array([c0, c1, c2, c3], dtype=np.int32)


# ===================== HELPER-SIDE LOCAL OBSERVABLES & 9-LEVEL SOLVER =====================
def helper_primary_hdr(l, inbox):
    entries = []
    for p in inbox:
        mode, k, slot_id, q_val, pr = decode(p.payload)
        if not l.x.visible[k]:
            continue
        g = l.x.h[k]
        leak = float(sq(g @ l.base).sum())
        f = (q_val + 1) / 256.0
        burden = leak * (1.0 - np.sqrt(1.0 - f)) ** 2 / (float(sq(g).sum()) + EPS)
        entries.append((leak * f * (1.0 + pr / 15.0) / (0.01 + burden), p, k, f, mode, pr))
    return max(entries, key=lambda v: v[0]) if entries else None


def helper_raw_features(l, hdr):
    """Extract 32 strictly local helper observables for incoming request `hdr` (ZERO sender CSI!)."""
    _, _p, k, f, mode, pr = hdr
    x = l.x
    ids = OWN[x.b]
    g = x.h[k]
    h = x.h[ids]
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
    v = np.array([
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
    return v


def helper_expand_40(raw32: np.ndarray):
    """Expand 32 local helper features into 40-D vector + physical regime id `r in {0: high_headroom, 1: critical, 2: has_weak}`."""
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


def helper_step_v15(l, k: int, f_eff: float, pr_mat):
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


def helper_forecast_4ue(l_helper, src_trp: int, helper_predict_fn) -> np.ndarray:
    """Strictly helper-local 4-UE capability forecast `{0, 1, 2, 3}` for sender `src_trp`'s 4 UEs (ZERO sender CSI!)."""
    out = np.zeros(K, dtype=np.int32)
    if float(l_helper.x.guard_tight) > 0.0:
        return out
    feats, idxs = [], []
    for j, k in enumerate(OWN[src_trp]):
        if l_helper.x.visible[k]:
            feats.append(helper_raw_features(l_helper, (0.0, None, int(k), 0.90, 1, 0)))
            idxs.append(j)
    if idxs:
        prob9, _ = helper_predict_fn(np.asarray(feats, dtype=np.float32))
        out[idxs] = 1 + (prob9[:, 4] > 0.5).astype(np.int32) + (prob9[:, 2] > 0.5).astype(np.int32)
    return out


# ===================== HIERARCHICAL ADAPTER + 8-BIT CAPABILITY ENDPOINT =====================
class OnlinePeerAdapterV15(OnlinePeerAdapterV4):
    """Hierarchical (TRP a, Local UE j, Helper b) + (TRP a, Helper b) Empirical-Bayes 1-bit Tracker
    with per-elapsed-slot forgetting (`gamma_slot=1.0` stationary, `< 1.0` dynamic shock adaptation).
    """
    def __init__(self, rcpt_mode: str = "ack1", gamma_slot: float = 1.0, decay_mode: str = "per_slot",
                 prior_ue_strength: float = 1.6):
        super().__init__(rcpt_mode=rcpt_mode, gamma_slot=gamma_slot, decay_mode=decay_mode)
        self.prior_ue_strength = float(prior_ue_strength)
        self.ue_obs = np.zeros((L, K, L), dtype=np.float64)
        self.ue_exec = np.zeros((L, K, L), dtype=np.float64)
        self.ue_last_slot = np.full((L, K, L), -1, dtype=np.int32)
        self.req_ue_map = {}

    def register_sent_v15(self, origin_slot: int, sub7: np.ndarray, nbr_chosen: np.ndarray, target_ues: np.ndarray):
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


class EndpointV15:
    """Per-deployment strictly causal async feedback endpoint supporting `none (24+0b)`, `old (24+1b)`, and `new (16+9b)`."""
    def __init__(self, rcpt_mode: str = "ack1", gamma_slot: float = 1.0, decay_mode: str = "per_slot", cap_ttl: int = 32):
        self.ad = OnlinePeerAdapterV15(rcpt_mode=rcpt_mode, gamma_slot=gamma_slot, decay_mode=decay_mode)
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
                      helper_predict_fn, forecast_cache: dict):
        self.ad.register_sent_v15(t_now, sub7, nch, target_ues)
        rm = "none" if proto_mode == "none" else "ack1"
        px, rc, _ = extract_causal_feedback_v11(ls, res, sub7, rcpt_mode=rm)
        msgs = []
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
                    word = pack_rcpt9(int(st == 0), forecast_cache[key])
                    ok, cap4 = unpack_rcpt9(word)
                    st = 1 - ok
                    info = pack((2, 2, 2, 2), cap4)
                else:
                    # Legacy 1-bit ACK only
                    ok = int(st == 0)
                    st = 1 - ok
                    info = -1
            msgs.append((src, dst, tag, action, st, info))
        self.bus.push_slot(t_now, truth, msgs, px, sub7, nch)


# ===================== SENDER-SIDE 13-ACTION OBSERVABLES & RULES =====================
def select_top2_candidate_ues_v15(l, adapter: OnlinePeerAdapterV15, a_trp: int, t_now: int):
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


def extract_sender_obs_v15(ls, ep: EndpointV15, t_now: int, proto_mode: str = "new"):
    """Extract strictly causal sender features + 8-bit 4-UE capability cache (zeros when proto_mode != 'new')."""
    u_feat = np.zeros((L, 2, U_DIM), dtype=np.float32)
    e_feat = np.zeros((L, 2, 3, E_DIM), dtype=np.float32)
    g_trp = np.zeros((L, G_DIM), dtype=np.float32)
    coll_mat = np.zeros((L, 3, 3), dtype=np.float32)
    cap_extra = np.zeros((L, 2, 3, 3), dtype=np.float32)  # [known, cap_grade, norm_age]
    mask13 = np.zeros((L, N_ACT13), dtype=bool)
    mask13[:, 0] = True
    cand_ues = np.full((L, 2), -1, dtype=np.int32)
    nbr_ues = np.zeros((L, 2, 3), dtype=np.int32)

    for a, late in enumerate(ls):
        l = causal(late)
        x = l.x
        u0, u1 = select_top2_candidate_ues_v15(l, ep.ad, a, t_now)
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


def build_candidate_matrix_v15(u_feat, e_feat, cap_extra, mask13, only_single: bool = False):
    """Build 32-D candidate epistemic feature matrix for all feasible actions (`only_single=True` scores Singles first!)."""
    m_sub = mask13[:, 1:].copy()
    if only_single:
        m_sub[:, [3, 4, 5, 9, 10, 11]] = False
    r, a = np.nonzero(m_sub)
    if len(r) == 0:
        return r, a, np.zeros((0, SENDER_CAND_DIM), dtype=np.float32), np.zeros(0, dtype=np.int64)
    u = u_feat[r, CAND_U12[a]]
    x = e_feat[r, CAND_U12[a], CAND_I12[a]]
    y = e_feat[r, CAND_U12[a], CAND_J12[a]]
    hx = cap_extra[r, CAND_U12[a], CAND_I12[a]]
    hy = cap_extra[r, CAND_U12[a], CAND_J12[a]]
    dual = (CAND_I12[a] != CAND_J12[a])
    swap = (x[:, 2] < y[:, 2])[:, None]
    v = np.where(swap, y, x)
    w = np.where(swap, x, y) * dual[:, None]
    tv = np.where(swap, hy, hx)
    tw = np.where(swap, hx, hy) * dual[:, None]
    gap = u[:, 4]
    width = 0.17 + 0.4 * u[:, 8]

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
    # Epistemic capability role: 0=Unprobed/Stale, 1=Helper-Constrained (h<=1), 2=Helper-Capable (h>=2)
    role = np.where(tv[:, 0] < 0.5, 0, np.where(tv[:, 1] <= 1.0, 1, 2)).astype(np.int64)
    val = np.stack([
        dual.astype(np.float32), u[:, 5], np.abs(u[:, 5]), u[:, 8], u[:, 12],
        np.tanh(gap / width), np.tanh((f0 + f1 - gap) / width), np.log1p(20.0 * (f0 + f1)),
        np.tanh((0.45 * (v[:, 2] + w[:, 2]) - gap) / width),
        (role == 0).astype(np.float32), (role == 1).astype(np.float32), (role == 2).astype(np.float32),
        *v0, *v1,
    ], axis=1).astype(np.float32)
    assert val.shape[1] == SENDER_CAND_DIM
    return r, a + 1, val, role


def build_flat_slot_vector(u_feat, e_feat, g_trp, coll_mat, cap_extra) -> np.ndarray:
    """Flatten complete per-TRP causal state into `(N, FLAT_IN_DIM)` for unstructured `FlatDense13` baseline."""
    B = len(u_feat)
    return np.concatenate([
        u_feat.reshape(B, -1), e_feat.reshape(B, -1), g_trp, coll_mat.reshape(B, 9), cap_extra.reshape(B, 18)
    ], axis=1).astype(np.float32)


def decode_act13_to_v15(actions13, cand_ues, nbr_ues, mask13):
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


def choose_multiue_rule_v15(ls, mask13, cand_ues, nbr_ues, cap_extra, ep: EndpointV15, t_now: int, *,
                            opp_thresh: float = 0.28, single_only: bool = False, proto_mode: str = "new",
                            budget: PerTRPBudgetTracker = None):
    """Upgraded Multi-UE Reliability & Capability-Aware Heuristic Rule Baseline."""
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
    """Create helper-side `act_cb` callback with exact solver call counting and 100% lossless per-slot caching."""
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

        # Single-request fast pre-screen (shared by ALL learned helper models & pre-screened rules)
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
                        step_cache[skey] = helper_step_v15(l, int(hdr[2]), f_eff, pr_mat)
                    w, eta = step_cache[skey]
                else:
                    w, eta = helper_step_v15(l, int(hdr[2]), f_eff, pr_mat)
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


def execute_slot_v15(ls, truth, t_now: int, actions13, cand_ues, nbr_ues, mask13,
                     ep: EndpointV15, proto_mode: str, helper_predict_fn, slot_caches: tuple,
                     helper_stats: dict = None, use_legacy_5step: bool = False, fixed_4grid: tuple = None):
    """Run one complete synchronous network slot with bit-exact 16+9b / 24+1b / 24+0b wire accounting."""
    sub7, tov, nch, mk7, target_ues = decode_act13_to_v15(actions13, cand_ues, nbr_ues, mask13)
    frames = build_cb_frames(ls, sub7, mk7, target_overrides=tov)
    if proto_mode == "new":
        # Bit-exact 16-bit forward wire round-trip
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
    ep.push_feedback(ls, t_now, truth, res, sub7, nch, target_ues, proto_mode, helper_predict_fn, forecast_cache)

    n_late = sum(1 for v in res.status.values() if v == "late")
    if proto_mode == "none":
        actual_wire = len(frames) * 24
        billed_unit = 24
    elif proto_mode == "old":
        actual_wire = len(frames) * 25 - n_late * 1
        billed_unit = 25
    else:
        # 16-bit request + 9-bit return receipt = 25-bit reserved; late packets consume ONLY 16 bits!
        actual_wire = len(frames) * 25 - n_late * 9
        billed_unit = 25
    return res, sub7, float(actual_wire), billed_unit
