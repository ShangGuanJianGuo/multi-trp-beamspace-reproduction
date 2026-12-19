"""Synchronous bit-exact network emulator. ONLY binary byte frames cross the TRP decision boundary."""
from dataclasses import dataclass
from collections import deque
import numpy as np
from phy_world_v9 import L, K, M, N, A, J, NB, BS, OWN, R, EPS, DATA, PROC, sq, normcols, air
from power import local, protect
from spatial import correct, projector

# Exact zero-padding bit widths: CB = 24 bits (3 bytes), JT = 48 bits (6 bytes), BEACON = 4 bits
CB = (2, 6, 4, 8, 4)
JT = (2, 6, 4, 10, 6, 12, 4, 4)
BEACON = (2, 1, 1)
JT_MAX_POWER = 0.22  # Realistic surplus CJT power cap (strictly governed by coupled LP protect()!)


def pack(width, fields):
    if len(width) != len(fields):
        raise ValueError("count")
    w = 0
    for x, n in zip(fields, width):
        if not 0 <= x < (1 << n):
            raise ValueError("field")
        w = (w << n) | int(x)
    return w


def unpack(width, w):
    if w < 0 or w >= (1 << sum(width)):
        raise ValueError("length")
    out = []
    for n in reversed(width):
        out.append(w & ((1 << n) - 1))
        w >>= n
    return tuple(reversed(out))


def decode(frame: bytes):
    size = len(frame)
    if size not in (3, 6):
        raise ValueError("length")
    fields = unpack(CB if size == 3 else JT, int.from_bytes(frame, "big"))
    if fields[0] not in ((1, 2) if size == 3 else (3,)):
        raise ValueError("mode")
    return fields


@dataclass(frozen=True)
class Packet:
    src: int
    dst: int
    payload: bytes
    data: int = -1

    @property
    def bits(self) -> int:
        return 8 * len(self.payload)


class Lamps:
    """Optional slow-timescale 4-bit neighbor headroom/risk/data-up beacon (every 20 slots = 10 ms)."""
    def __init__(self):
        self.history = [deque(maxlen=20) for _ in BS]
        self.ready = np.full(L, -1)
        self.pending = deque()

    def tick(self, ls):
        n = ls[0].x.slot
        while self.pending and self.pending[0][0] <= n:
            self.ready = self.pending.popleft()[1]
        if n % 20:
            return 0
        vals = []
        for b, l in enumerate(ls):
            hist = [i for row in self.history[b] for i in row]
            vals.append(
                pack(
                    BEACON,
                    (
                        np.searchsorted([0.10, 0.18, 0.24], l.head),
                        bool(hist and np.mean(hist) < 0.65),
                        int(l.x.data_up),
                    ),
                )
            )
        self.pending.append((n + 1 + int(2 * ls[0].x.lead), np.array(vals)))
        return 4 * 8 * L


def request(l, b, mode: int, value: float) -> Packet:
    x = l.x
    i = l.target
    k = x.b * K + i
    pr = int(np.clip(round(15.0 * (R - l.r[i]) / R), 0, 15))
    hdr = (mode, k, x.slot % 16)
    if mode == 3:
        ph = int(round(np.angle(x.h[k] @ l.base[:, i]) * 1024.0 / (2.0 * np.pi))) % 1024
        idx = (x.slot * N + k) % 4096
        q_pw = int(np.clip(round(value * 64.0 / JT_MAX_POWER) - 1, 0, 63))
        fields = hdr + (ph, q_pw, idx, x.cal_version, pr)
        return Packet(x.b, int(b), pack(JT, fields).to_bytes(6, "big"), idx)
    q_val = int(np.clip(round(256.0 * value) - 1, 0, 255))
    return Packet(x.b, int(b), pack(CB, hdr + (q_val, pr)).to_bytes(3, "big"))


def choose_rule(l, policy: int, lights=None, cui_siir: bool = False):
    """Rule-based causal policies:
    policy=0: Local_Opt
    policy=1: Single-CB only (24b)
    policy=2: Dual-CB only (48b)
    policy=3: CJT only (48b + DATA)
    policy=4: Strong multi-regime D_k rule
    cui_siir=True: Cui et al. (2016) SIIR-threshold nulling baseline
    """
    x = l.x
    j = l.target
    if policy == 0 or not x.on[j] or l.r[j] >= R + 0.28:
        return []
    nb = x.nbr[j]
    ii = x.contributors[j]
    beta = x.rsrp[j]
    deficit = max(l.d[j], 0.04)
    c = x.cap[nb]
    available = (x.delay[nb] + PROC < x.lead) & (c >= 24)
    if cui_siir:
        # Cui (2016): request nulling from dominant interferer(s) whose INR exceeds threshold
        sig = l.g[j, j] * l.p[j]
        siir = sig / np.maximum(ii, EPS)
        cand = np.flatnonzero(available & (siir < 4.0) & (ii > 0.25 * deficit))
        if not len(cand) or x.tx < 24:
            return []
        top_c = cand[np.argsort(-ii[cand])]
        if len(top_c) >= 2 and x.tx >= 48 and ii[top_c[0]] < deficit:
            return [request(l, nb[t], 2, 0.92) for t in top_c[:2]]
        return [request(l, nb[top_c[0]], 1, 0.92)]

    rank = np.ones(3)
    data = np.ones(3, dtype=bool)
    if lights is not None:
        for idx, b in enumerate(nb):
            if lights[b] >= 0:
                head, reject, ok = unpack(BEACON, int(lights[b]))
                rank[idx] = (0.76 + 0.08 * head) * (1.0 - 0.23 * reject)
                data[idx] = bool(ok)

    top = np.argsort(-ii * available * rank)
    a, b = top[:2]
    allow = data & (x.datatx[nb] >= DATA) & (c >= 48) & available & (x.tx >= 48)
    jt_score = beta * (x.drift[nb] ** 2) * rank * allow
    jt = int(jt_score.argmax())
    dual = bool(available[b] and x.tx >= 48)

    mode = policy
    if policy == 4:
        if jt_score[jt] > 0 and x.drift[nb[jt]] > 0.78 and (0.95 * (ii[a] + ii[b] * dual) < deficit or ii[a] < 1.2):
            mode = 3
        elif dual and (0.35 * ii[a] < deficit or ii[b] > 0.18 * ii[a]):
            mode = 2
        else:
            mode = 1

    if mode == 3 and allow[jt]:
        return [request(l, nb[jt], 3, 0.13)]
    if mode == 2 and dual:
        f = float(np.clip(2.0 * deficit / (ii[a] + ii[b] + EPS), 0.85, 0.995))
        return [request(l, nb[t], 2, f) for t in (a, b)]
    if mode == 1 and available[a] and x.tx >= 24:
        return [request(l, nb[a], 1, float(np.clip(2.0 * deficit / (ii[a] + EPS), 0.85, 0.995)))]
    return []


def unit(x):
    return x / (np.linalg.norm(x) + EPS)


def help_dir(l, k, ph):
    x = l.x
    h = x.h[OWN[x.b]][x.on]
    g = x.h[k]
    ext = l.external.copy()
    ext[k] = False
    z = x.h[ext]
    metric = np.eye(M) + z.conj().T @ (z / (1.0 + sq(z).sum(axis=1, keepdims=True))) * 3.0
    r = np.linalg.solve(metric, np.column_stack((g.conj(), h.conj().T)))
    v = r[:, 0]
    if len(h):
        v = v - r[:, 1:] @ np.linalg.solve(h @ r[:, 1:], h @ v)
    return unit(v) * np.exp(1j * (ph * 2.0 * np.pi / 1024.0 - np.angle(g @ v) - x.phase_corr[A[k]]))


def act(l, inbox, locked):
    """Single atomic final commit per TRP. Rejects conflicting edits on a phase-locked CJT source."""
    x = l.x
    w = l.base.copy()
    v = np.zeros(M, dtype=complex)
    who = -1
    accepted = []
    if locked or not inbox:
        return w, v, who, accepted
    valid = [(p, decode(p.payload)) for p in inbox]
    valid = [(p, u) for p, u in valid if x.visible[u[1]]]
    pr = projector(l)

    # 1. Admit at most 1 CJT request (highest priority feasible)
    for p, u in sorted(valid, key=lambda z: -z[1][-1]):
        if u[0] != 3:
            continue
        k = u[1]
        direction = help_dir(l, k, u[3])
        for fac in (1.0, 0.65, 0.35, 0.16):
            test = direction * np.sqrt((u[4] + 1) * JT_MAX_POWER / 64.0 * fac)
            trial = protect(l, normcols(correct(l, pr, w, test, {})), test, [])
            if trial is not None:
                w, v, who = trial, test, k
                accepted.append(p)
                break
        if who >= 0:
            break

    # 2. Admit concurrent CB requests greedily, re-solving coupled LP after each admission
    cb = []
    for p, u in valid:
        if u[0] == 3:
            continue
        g = x.h[u[1]]
        leak = sq(g @ w).sum()
        f = (u[3] + 1) / 256.0
        burden = leak * (1.0 - np.sqrt(1.0 - f)) ** 2 / (sq(g).sum() + EPS)
        cb.append((leak * f * (1.0 + u[-1] / 15.0) / (0.01 + burden), p, u))

    done = {}
    for _, p, u in sorted(cb, key=lambda z: -z[0]):
        k = u[1]
        g = x.h[k]
        before = sq(g @ w).sum()
        for fac in (1.0, 0.76, 0.50, 0.28, 0.12):
            eta = 1.0 - np.sqrt(1.0 - (u[3] + 1) / 256.0 * fac)
            gates = {m: val / (sq(x.h[m] @ l.base).sum() + EPS) for m, val in done.items()}
            gates[k] = (1.0 - eta) ** 2
            trial = protect(l, normcols(correct(l, pr, w, v, gates)), v, done)
            if trial is None:
                continue
            after = sq(g @ trial).sum()
            if after >= before - 1e-9 or any(sq(x.h[m] @ trial).sum() > bound + 1e-9 for m, bound in done.items()):
                continue
            w = trial
            done[k] = after
            accepted.append(p)
            break

    return w, v, who, accepted


@dataclass
class Outcome:
    w: np.ndarray
    jt: list
    sent: list
    accepted: list
    status: dict
    ctrl: np.ndarray
    data: np.ndarray
    rx: np.ndarray
    drx: np.ndarray
    beacon: int
    se: np.ndarray
    lamps: np.ndarray


def execute(ls, t, policy=4, lamps=None, manual=None, cui_siir: bool = False) -> Outcome:
    beacon = lamps.tick(ls) if lamps is not None else 0
    lights = lamps.ready if lamps is not None else None
    sent = [] if manual is None else list(manual)
    if manual is None:
        for l in ls:
            sent.extend(choose_rule(l.preview or l, policy, lights, cui_siir=cui_siir))

    ctrl = np.zeros((L, L), dtype=int)
    data = np.zeros_like(ctrl)
    rx = np.zeros(L, dtype=int)
    drx = np.zeros(L, dtype=int)
    locked = np.zeros(L, dtype=bool)
    inbox = [[] for _ in BS]
    status = {}

    for p in sorted(sent, key=lambda pkt: t.bh[pkt.src, pkt.dst] + (t.extra[pkt.src, pkt.dst] if pkt.bits == 48 else 0.0)):
        a, b = p.src, p.dst
        x = ls[b].x
        assert b in NB[a]
        ctrl[a, b] += p.bits
        joint = p.bits == 48
        if joint:
            locked[a] = True
            data[a, b] += DATA
        try:
            u = decode(p.payload)
        except ValueError:
            status[p] = "invalid"
            continue
        if u[1] // K != a or u[2] != x.slot % 16 or (joint and u[6] != x.cal_version):
            status[p] = "context"
            continue
        if t.bh[a, b] + PROC > x.lead:
            status[p] = "late"
            continue
        if rx[b] + p.bits > x.rx:
            status[p] = "ingress"
            continue
        rx[b] += p.bits
        if joint:
            if t.bh[a, b] + t.extra[a, b] + PROC > x.lead:
                status[p] = "late-data"
                continue
            if drx[b] + DATA > x.datarx or p.data != u[5] or p.data != (x.slot * N + u[1]) % 4096:
                status[p] = "no-data"
                continue
            drx[b] += DATA
        inbox[b].append(p)
        status[p] = "denied"

    w = np.zeros((L, M, K), dtype=complex)
    jt = []
    accepted = []
    for b, l in enumerate(ls):
        x = l.x
        assert (ctrl[b] <= x.cap).all() and ctrl[b].sum() <= x.tx
        assert (data[b] <= x.datatx).all() and data[b].sum() <= DATA
        assert rx[b] <= x.rx and drx[b] <= x.datarx
        w[b], v, k, items = act(l, inbox[b], locked[b])
        if k >= 0:
            jt.append((b, k, v))
        assert sq(w[b]).sum() + sq(v).sum() <= 1.0 + 1e-9
        accepted.extend(items)
        for p in items:
            status[p] = "ok"
        if lamps is not None:
            lamps.history[b].append([status[p] == "ok" for p in inbox[b]])

    se = air(t.h, w, t.f, t.psi, jt)[0]
    return Outcome(
        w=w, jt=jt, sent=sent, accepted=accepted, status=status,
        ctrl=ctrl, data=data, rx=rx, drx=drx, beacon=beacon, se=se,
        lamps=np.full(L, -1) if lights is None else lights.copy(),
    )
