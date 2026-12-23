"""V11-WCL Asynchronous Receipt Bus, Per-Elapsed-Slot Peer Adapter, and Finite-Horizon Bellman Budget Controller.

Fixes EVERY engineering & methodological flaw audited in V10.1:
1. Exact `(origin_slot, src, dst, req_id, req_mode, status_code, grade)` receipt correlation:
   Dual-CB's two 24-bit packets are tracked as one Dual action, NEVER merged into Single-CB.
2. Per-ELAPSED-SLOT exponential forgetting toward prior mean (plus optional per-receipt mode for ablation).
3. Explicit `src_ids` in `query()` fixing the V10.1 single-TRP `(1, 3)` index-0 bug.
4. Supports optional `fixed_reveal=True` (all receipts revealed uniformly at t+3) to isolate
   timing side-channel effects when comparing 1-bit vs 2-bit receipts.
5. Exact finite-horizon (H=2..4) local Bellman opportunity-cost table `V_H(c, h)` in the same
   unit as crossing probability `q_a(x)` (expected rescued UEs), strictly causal using dev local history.
"""
import heapq
import numpy as np
from phy_world_v15 import L, K, PROC
from frontend_v15 import MODES, FIRST, SECOND, action_cost_bits


class AsyncFeedbackBusV11:
    """Strict asynchronous feedback queue for receipts (t+2 normal / t+3 timeout, or fixed t+3) and UE SE (t+3)."""
    def __init__(self, se_delay_slots: int = 3, timeout_slots: int = 3, fixed_reveal: bool = False):
        self.se_delay_slots = int(se_delay_slots)
        self.timeout_slots = int(timeout_slots)
        self.fixed_reveal = bool(fixed_reveal)
        self._rcpt_heap = []
        self._se_heap = []
        self._seq = 0

    def push_slot(self, t_slot: int, truth, receipts: list, proxy_se_u8: np.ndarray,
                  actions: np.ndarray, nbr_ids: np.ndarray):
        for (src, dst, req_id, req_mode, status_code, grade) in receipts:
            if self.fixed_reveal:
                arr_t = t_slot + self.timeout_slots
            elif status_code == 2:
                # Forward timeout inferred after timeout_slots
                arr_t = t_slot + self.timeout_slots
            else:
                # Forward + reverse propagation + processing
                rtt_ms = float(truth.bh[src, dst] + truth.bh[dst, src]) + PROC
                delay_slots = max(2, int(np.ceil(rtt_ms / 0.5)) + 1)
                arr_t = t_slot + min(delay_slots, self.timeout_slots + 1)
            self._seq += 1
            heapq.heappush(
                self._rcpt_heap,
                (arr_t, self._seq, (t_slot, int(src), int(dst), int(req_id), int(req_mode), int(status_code), int(grade))),
            )

        self._seq += 1
        heapq.heappush(
            self._se_heap,
            (t_slot + self.se_delay_slots, self._seq, (t_slot, proxy_se_u8.copy(), actions.copy(), nbr_ids.copy())),
        )

    def pop_arrived(self, t_now: int):
        arr_r, arr_se = [], []
        while self._rcpt_heap and self._rcpt_heap[0][0] <= t_now:
            arr_r.append(heapq.heappop(self._rcpt_heap)[2])
        while self._se_heap and self._se_heap[0][0] <= t_now:
            arr_se.append(heapq.heappop(self._se_heap)[2])
        return arr_r, arr_se


class OnlinePeerAdapterV4:
    """Strictly causal per-TRP peer reliability & suppression estimator with per-elapsed-slot forgetting."""
    GRADE_CENTERS = (0.0, 0.20, 0.45, 0.80)

    def __init__(self, rcpt_mode: str = "ack1", gamma_slot: float = 1.0,
                 decay_mode: str = "per_slot", prior_n: float = 2.5):
        assert rcpt_mode in ("none", "ack1", "status2", "quality2")
        assert decay_mode in ("per_slot", "per_receipt")
        self.rcpt_mode = rcpt_mode
        self.gamma_slot = float(gamma_slot)
        self.decay_mode = decay_mode

        # Prior parameters matching physical baseline
        self.prior_arr_n = float(prior_n)
        self.prior_arr_mu = 2.0 / 2.5
        self.prior_acc_n = 2.8
        self.prior_acc_mu = 2.2 / 2.8
        self.mu_exec = self.prior_arr_mu * self.prior_acc_mu  # 0.628571...
        self.prior_exec_n = float(prior_n)
        self.prior_eta_n = 3.0
        self.prior_eta_mu = 0.45

        # Posterior sufficient statistics (L, L)
        self.exec_n = np.full((L, L), self.prior_exec_n, dtype=np.float64)
        self.exec_s = np.full((L, L), self.prior_exec_n * self.mu_exec, dtype=np.float64)

        self.arr_n = np.full((L, L), self.prior_arr_n, dtype=np.float64)
        self.arr_s = np.full((L, L), self.prior_arr_n * self.prior_arr_mu, dtype=np.float64)
        self.acc_n = np.full((L, L), self.prior_acc_n, dtype=np.float64)
        self.acc_s = np.full((L, L), self.prior_acc_n * self.prior_acc_mu, dtype=np.float64)

        self.eta_n = np.full((L, L), self.prior_eta_n, dtype=np.float64)
        self.eta_s = np.full((L, L), self.prior_eta_n * self.prior_eta_mu, dtype=np.float64)

        self.last_update_slot = np.full((L, L), -1, dtype=np.int32)
        self.obs_count = np.zeros((L, L), dtype=np.float64)

        # Exact correlation buffer for Dual-CB action-level summaries: key=(origin_slot, src, req_id)
        self.pending_dual = {}
        self.dual_req_pairs = {}
        self.dual_action_stats = np.zeros((L, 4), dtype=np.float64)  # (00, 10, 01, 11) per TRP

    def register_dual_sent(self, t_slot: int, actions: np.ndarray, nbr_ids: np.ndarray, req_ids=None):
        """Record canonical (dst_first, dst_second) candidate ordering for Dual-CB requests."""
        for a in range(L):
            act = int(actions[a])
            if MODES[act] == 2:
                rid = a if req_ids is None else int(req_ids[a])
                d0 = int(nbr_ids[a, int(FIRST[act])])
                d1 = int(nbr_ids[a, int(SECOND[act])])
                self.dual_req_pairs[(int(t_slot), int(a), rid)] = (d0, d1)

    def _decay_pair(self, a: int, b: int, t_now: int):
        g = self.gamma_slot
        if g >= 1.0 - 1e-12:
            return
        if self.decay_mode == "per_slot":
            prev = int(self.last_update_slot[a, b])
            if prev < 0 or t_now <= prev:
                return
            fac = g ** (t_now - prev)
        else:
            fac = g
        # Decay EXCESS over prior so stale peers revert cleanly to prior (never collapse to 0/0!)
        self.exec_n[a, b] = self.prior_exec_n + fac * (self.exec_n[a, b] - self.prior_exec_n)
        self.exec_s[a, b] = self.prior_exec_n * self.mu_exec + fac * (self.exec_s[a, b] - self.prior_exec_n * self.mu_exec)
        self.arr_n[a, b] = self.prior_arr_n + fac * (self.arr_n[a, b] - self.prior_arr_n)
        self.arr_s[a, b] = self.prior_arr_n * self.prior_arr_mu + fac * (self.arr_s[a, b] - self.prior_arr_n * self.prior_arr_mu)
        self.acc_n[a, b] = self.prior_acc_n + fac * (self.acc_n[a, b] - self.prior_acc_n)
        self.acc_s[a, b] = self.prior_acc_n * self.prior_acc_mu + fac * (self.acc_s[a, b] - self.prior_acc_n * self.prior_acc_mu)
        self.eta_n[a, b] = self.prior_eta_n + fac * (self.eta_n[a, b] - self.prior_eta_n)
        self.eta_s[a, b] = self.prior_eta_n * self.prior_eta_mu + fac * (self.eta_s[a, b] - self.prior_eta_n * self.prior_eta_mu)
        self.obs_count[a, b] *= fac

    def ingest_arrived(self, arr_rcpts: list, t_now: int):
        if self.rcpt_mode == "none":
            return
        for (origin_slot, a, b, req_id, req_mode, status_code, grade) in arr_rcpts:
            self._decay_pair(a, b, t_now)
            ok = 1.0 if status_code == 0 else 0.0

            # 1-bit binary execution update (used by ack1 & quality2)
            self.exec_n[a, b] += 1.0
            self.exec_s[a, b] += ok
            self.obs_count[a, b] += 1.0

            # 2-bit status decomposition (ONLY used when rcpt_mode == 'status2')
            if self.rcpt_mode == "status2":
                arrived_ok = 0.0 if status_code == 2 else 1.0
                self.arr_n[a, b] += 1.0
                self.arr_s[a, b] += arrived_ok
                if status_code != 2:
                    self.acc_n[a, b] += 1.0
                    self.acc_s[a, b] += ok

            # 2-bit suppression grade (ONLY used when rcpt_mode == 'quality2')
            if self.rcpt_mode == "quality2" and ok > 0.5 and grade > 0:
                self.eta_n[a, b] += 1.0
                self.eta_s[a, b] += self.GRADE_CENTERS[grade]

            self.last_update_slot[a, b] = t_now

            # Action-level Dual-CB correlation (order-invariant by canonical dst pair & deduplicated by dst!)
            if req_mode == 2:
                key = (origin_slot, a, req_id)
                rec = self.pending_dual.setdefault(key, {})
                rec[int(b)] = int(ok)
                if len(rec) == 2:
                    pair_ord = self.dual_req_pairs.pop(key, None)
                    if pair_ord is not None and pair_ord[0] in rec and pair_ord[1] in rec:
                        d0, d1 = pair_ord
                    else:
                        d0, d1 = sorted(rec.keys())
                    o0, o1 = rec[d0], rec[d1]
                    idx4 = (o0 << 1) | o1
                    self.dual_action_stats[a, idx4] += 1.0
                    del self.pending_dual[key]

    def query(self, nbr_ids: np.ndarray, t_now: int = 0, src_ids=None):
        """Return strictly causal per-neighbor statistics for `src_ids` (fixes V10.1 single-row index-0 bug!).

        Returns dict of arrays shaped `(B, 3)` float32:
          p_exec   : posterior probability of execution in (0, 1)
          rel      : normalized reliability `clip(p_exec / mu_exec, 0.06, 1.45)`
          eff_n    : normalized effective observation count `log1p(obs_count) / 4.0`
          info_age : normalized staleness in `[0, 1]`
          eta_est  : posterior suppression estimate (constant 0.45 unless rcpt_mode == 'quality2')
        """
        nbr_arr = np.asarray(nbr_ids, dtype=np.int32)
        B = nbr_arr.shape[0]
        if src_ids is None:
            assert B == L, f"When querying subset of TRPs (B={B} != {L}), src_ids must be passed explicitly!"
            s_arr = np.arange(L, dtype=np.int32)
        else:
            s_arr = np.asarray(src_ids, dtype=np.int32)
            assert len(s_arr) == B

        p_exec = np.empty((B, 3), dtype=np.float32)
        eff_n = np.empty((B, 3), dtype=np.float32)
        info_age = np.empty((B, 3), dtype=np.float32)
        eta_est = np.empty((B, 3), dtype=np.float32)

        for row in range(B):
            a = int(s_arr[row])
            for m in range(3):
                b = int(nbr_arr[row, m])
                # Compute non-mutating decayed view at query time t_now
                fac = 1.0
                prev = int(self.last_update_slot[a, b])
                if self.gamma_slot < 1.0 - 1e-12 and self.decay_mode == "per_slot" and prev >= 0 and t_now > prev:
                    fac = self.gamma_slot ** (t_now - prev)

                if self.rcpt_mode == "status2":
                    an = self.prior_arr_n + fac * (self.arr_n[a, b] - self.prior_arr_n)
                    as_ = self.prior_arr_n * self.prior_arr_mu + fac * (self.arr_s[a, b] - self.prior_arr_n * self.prior_arr_mu)
                    cn = self.prior_acc_n + fac * (self.acc_n[a, b] - self.prior_acc_n)
                    cs_ = self.prior_acc_n * self.prior_acc_mu + fac * (self.acc_s[a, b] - self.prior_acc_n * self.prior_acc_mu)
                    pe = (as_ / an) * (cs_ / cn)
                else:
                    en = self.prior_exec_n + fac * (self.exec_n[a, b] - self.prior_exec_n)
                    es = self.prior_exec_n * self.mu_exec + fac * (self.exec_s[a, b] - self.prior_exec_n * self.mu_exec)
                    pe = es / en

                if self.rcpt_mode == "quality2":
                    hn = self.prior_eta_n + fac * (self.eta_n[a, b] - self.prior_eta_n)
                    hs = self.prior_eta_n * self.prior_eta_mu + fac * (self.eta_s[a, b] - self.prior_eta_n * self.prior_eta_mu)
                    ee = hs / hn
                else:
                    ee = self.prior_eta_mu

                p_exec[row, m] = float(np.clip(pe, 0.02, 0.99))
                eff_n[row, m] = float(np.log1p(max(0.0, self.obs_count[a, b] * fac)) / 4.0)
                age = 40.0 if prev < 0 else float(max(0, t_now - prev))
                info_age[row, m] = float(min(1.0, age / 40.0))
                eta_est[row, m] = float(np.clip(ee, 0.15, 0.90))

        rel = np.clip(p_exec / self.mu_exec, 0.06, 1.45).astype(np.float32)
        return {
            "p_exec": p_exec,
            "rel": rel,
            "eff_n": eff_n,
            "info_age": info_age,
            "eta_est": eta_est,
        }


class PerTRPBudgetTracker:
    """Tracks per-TRP token bucket (Regime II) and strictly causal local request-load EMA `h`."""
    def __init__(self, refill_B: int = 0, cap_C: int = 104, rcpt_bits: int = 1,
                 warm_slots: int = 40, load_alpha: float = 0.12):
        self.enabled = int(refill_B) > 0
        self.B = int(refill_B)
        self.C = int(cap_C)
        self.rcpt_bits = int(rcpt_bits)
        self.unit = 24 + self.rcpt_bits
        self.warm_slots = int(warm_slots)
        self.load_alpha = float(load_alpha)
        self.credit = np.zeros(L, dtype=np.int32)
        self.load_ema = np.full(L, 0.50, dtype=np.float64)

    def start_slot(self, t_idx: int):
        if self.enabled:
            if t_idx == self.warm_slots:
                self.credit.fill(0)
            self.credit = np.minimum(self.C, self.credit + self.B)

    def update_load(self, actionable_mask: np.ndarray):
        """Update strictly causal local EMA of whether TRP `a` has an actionable weak/at-risk request."""
        self.load_ema = (1.0 - self.load_alpha) * self.load_ema + self.load_alpha * actionable_mask.astype(np.float64)

    def load_bins(self) -> np.ndarray:
        """Discretize local request-load EMA into 4 bins {0, 1, 2, 3}."""
        return np.searchsorted([0.35, 0.55, 0.75], self.load_ema).astype(np.int32)

    def can_afford_mask(self, mask: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return mask
        out = mask.copy()
        for a in range(L):
            c = int(self.credit[a])
            if c < self.unit:
                out[a, 1:] = False
            elif c < 2 * self.unit:
                out[a, 4:7] = False
        return out

    def charge(self, actions: np.ndarray) -> np.ndarray:
        costs = np.array([action_cost_bits(int(act), self.rcpt_bits) for act in actions], dtype=np.int32)
        if self.enabled:
            self.credit -= costs
            assert (self.credit >= 0).all(), f"Negative credit detected: {self.credit}"
        return costs


class LocalBellmanTable:
    """Exact finite-horizon (H steps) local value table V_H(c, h) in crossing-probability units!

    J(a) = q_hat_a(x) + V_H(min(C, c - b_a + B), h),   b_a <= c.
    Zero future-arrival leakage: estimated strictly from dev-set empirical (d1, d2) distributions per load bin `h`.
    """
    def __init__(self, B: int, C: int = 104, unit: int = 25, horizon: int = 4, n_hbins: int = 4, discount: float = 0.96):
        self.B = int(B)
        self.C = int(C)
        self.unit = int(unit)
        self.horizon = int(horizon)
        self.n_hbins = int(n_hbins)
        self.discount = float(discount)
        self.V = np.zeros((self.n_hbins, self.C + 1), dtype=np.float64)

    def fit_from_samples(self, h_bins: np.ndarray, d1_arr: np.ndarray, d2_arr: np.ndarray,
                         p_active_by_h: np.ndarray, discount: float = 0.96, single_only: bool = False):
        """Run finite-horizon empirical backward DP over c in [0..C] for each local load bin h."""
        self.discount = float(discount)
        V = np.zeros((self.n_hbins, self.C + 1), dtype=np.float64)
        c_grid = np.arange(self.C + 1, dtype=np.int32)
        nxt0 = np.minimum(self.C, c_grid + self.B)
        nxt1 = np.minimum(self.C, np.maximum(0, c_grid - self.unit) + self.B)
        nxt2 = np.minimum(self.C, np.maximum(0, c_grid - 2 * self.unit) + self.B)

        # Subsample up to 4000 empirical draws per load bin for fast empirical expectation
        rng = np.random.default_rng(12345)
        per_h = []
        for h in range(self.n_hbins):
            ix = np.arange(len(d1_arr)) if self.n_hbins == 1 else np.flatnonzero(h_bins == h)
            if len(ix) < 50:
                ix = np.arange(len(d1_arr))
            if len(ix) > 4000:
                ix = rng.choice(ix, size=4000, replace=False)
            p_h = float(np.mean(p_active_by_h)) if self.n_hbins == 1 else float(p_active_by_h[h])
            per_h.append((d1_arr[ix].astype(np.float64), d2_arr[ix].astype(np.float64), p_h))

        for _ in range(self.horizon):
            V_new = np.zeros_like(V)
            for h in range(self.n_hbins):
                d1, d2, p_act = per_h[h]
                v_prev = V[h]
                v0_next = self.discount * v_prev[nxt0]  # (C+1,)
                v1_next = self.discount * v_prev[nxt1]
                v2_next = self.discount * v_prev[nxt2]
                # For each c in 0..C, compute E[max_{a: b_a <= c} (delta_a + discount * V(T(c,a)))]
                for c in range(self.C + 1):
                    val_idle = v0_next[c]
                    best = np.full(len(d1), v0_next[c], dtype=np.float64)
                    if c >= self.unit:
                        best = np.maximum(best, d1 + v1_next[c])
                    if (not single_only) and c >= 2 * self.unit:
                        best = np.maximum(best, d1 + d2 + v2_next[c])
                    V_new[h, c] = (1.0 - p_act) * val_idle + p_act * float(best.mean())
            V = V_new
        self.V = V
        return self

    def next_value(self, c: int, act: int, h: int) -> float:
        m = int(MODES[act])
        cost = 0 if m == 0 else (self.unit if m == 1 else 2 * self.unit)
        c_next = min(self.C, max(0, int(c) - cost) + self.B)
        h_idx = 0 if self.n_hbins == 1 else int(h)
        return float(self.V[h_idx, c_next])

    def marginal_costs(self, c: int, h: int):
        """Return finite discounted (opp_cost_1st_pkt, opp_cost_2nd_pkt) matching backward recursion exactly."""
        v0 = self.next_value(c, 0, h)
        v1 = self.next_value(c, 1, h) if c >= self.unit else v0
        v2 = self.next_value(c, 4, h) if c >= 2 * self.unit else v1
        return max(0.0, self.discount * (v0 - v1)), max(0.0, self.discount * (v1 - v2))

    def to_dict(self):
        return {
            "B": self.B, "C": self.C, "unit": self.unit, "horizon": self.horizon,
            "n_hbins": self.n_hbins, "discount": self.discount, "V": self.V.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict):
        obj = cls(d["B"], d["C"], d["unit"], d["horizon"], d["n_hbins"], discount=d.get("discount", 0.96))
        obj.V = np.asarray(d["V"], dtype=np.float64)
        return obj
