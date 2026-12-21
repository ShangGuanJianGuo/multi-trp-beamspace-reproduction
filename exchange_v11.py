"""CB-only bit-exact synchronous network emulator with optional lossless per-slot inbox caching.

ONLY 24-bit (3-byte) CB binary frames cross the TRP decision boundary.
Also computes helper-local suppression `eta_hat` (using helper's own refreshed channel, NEVER truth)
strictly for the 2-bit suppression-grade receipt ablation.
"""
from dataclasses import dataclass
import numpy as np
from phy_world_v11 import L, K, M, NB, BS, R, EPS, PROC, sq, normcols, air_cb
from power_v11 import protect
from spatial_v11 import correct, projector

# Exact zero-padding bit widths: CB = 24 bits (3 bytes)
CB = (2, 6, 4, 8, 4)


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
    if len(frame) != 3:
        raise ValueError("length")
    fields = unpack(CB, int.from_bytes(frame, "big"))
    if fields[0] not in (1, 2):
        raise ValueError("mode")
    return fields


@dataclass(frozen=True)
class Packet:
    src: int
    dst: int
    payload: bytes
    req_id: int = 0   # Local sender-side correlation tag (not transmitted; sender matches receipt by slot/dst/order)

    @property
    def bits(self) -> int:
        return 8 * len(self.payload)


def request_cb(l, b: int, mode: int, value: float, req_id: int = 0, target_override: int = -1) -> Packet:
    assert mode in (1, 2)
    x = l.x
    i = l.target if target_override < 0 else int(target_override)
    k = x.b * K + i
    pr = int(np.clip(round(15.0 * (R - l.r[i]) / R), 0, 15))
    q_val = int(np.clip(round(256.0 * value) - 1, 0, 255))
    hdr = (mode, k, x.slot % 16, q_val, pr)
    return Packet(x.b, int(b), pack(CB, hdr).to_bytes(3, "big"), req_id=req_id)


def act_cb(l, inbox):
    """Helper TRP independent CB admission, 5-step backoff spatial projection, and coupled SINR LP."""
    x = l.x
    w = l.base.copy()
    accepted = []
    if not inbox:
        return w, accepted, {}

    valid = [(p, decode(p.payload)) for p in inbox]
    valid = [(p, u) for p, u in valid if x.visible[u[1]]]
    if not valid:
        return w, accepted, {}

    pr = projector(l)
    cb = []
    for p, u in valid:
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
            trial = protect(l, normcols(correct(l, pr, w, gates)), done)
            if trial is None:
                continue
            after = sq(g @ trial).sum()
            if after >= before - 1e-9 or any(sq(x.h[m] @ trial).sum() > bound + 1e-9 for m, bound in done.items()):
                continue
            w = trial
            done[k] = after
            accepted.append(p)
            break

    # Helper-local suppression estimate for accepted packets (strictly using helper's own x.h, never truth)
    eta_hat = {}
    for p in accepted:
        u = decode(p.payload)
        k = u[1]
        g = x.h[k]
        b0 = float(sq(g @ l.base).sum())
        b1 = float(sq(g @ w).sum())
        eta_hat[p] = float(np.clip(1.0 - b1 / (b0 + EPS), 0.0, 1.0)) if b0 > 1e-12 else 0.0

    return w, accepted, eta_hat


@dataclass
class Outcome:
    w: np.ndarray
    sent: list
    accepted: list
    status: dict
    eta_hat: dict
    ctrl: np.ndarray
    rx: np.ndarray
    se: np.ndarray


def execute_cb(ls, t, manual, act_cache=None) -> Outcome:
    sent = list(manual)
    ctrl = np.zeros((L, L), dtype=int)
    rx = np.zeros(L, dtype=int)
    inbox = [[] for _ in BS]
    status = {}

    # Arrivals ordered by backhaul latency t.bh[src, dst]
    for p in sorted(sent, key=lambda pkt: t.bh[pkt.src, pkt.dst]):
        a, b = p.src, p.dst
        x = ls[b].x
        assert b in NB[a]
        ctrl[a, b] += p.bits
        try:
            u = decode(p.payload)
        except ValueError:
            status[p] = "invalid"
            continue
        if u[1] // K != a or u[2] != x.slot % 16:
            status[p] = "context"
            continue
        if t.bh[a, b] + PROC > x.lead:
            status[p] = "late"
            continue
        if rx[b] + p.bits > x.rx:
            status[p] = "ingress"
            continue
        rx[b] += p.bits
        inbox[b].append(p)
        status[p] = "denied"

    w = np.zeros((L, M, K), dtype=complex)
    accepted = []
    eta_hat = {}
    for b, l in enumerate(ls):
        x = l.x
        assert (ctrl[b] <= x.cap).all() and ctrl[b].sum() <= x.tx
        assert rx[b] <= x.rx
        if act_cache is not None:
            # Key uses ONLY payload bytes & (src, dst) so caching is 100% invariant across identical wire frames!
            key = (b, tuple((p.src, p.dst, p.payload) for p in inbox[b]))
            if key not in act_cache:
                w_b, acc_b, eh_b = act_cb(l, inbox[b])
                acc_idx = [inbox[b].index(p) for p in acc_b]
                eh_idx = {inbox[b].index(p): v for p, v in eh_b.items()}
                act_cache[key] = (w_b, acc_idx, eh_idx)
            w_b, acc_idx, eh_idx = act_cache[key]
            w[b] = w_b
            acc_b = [inbox[b][i] for i in acc_idx]
            for i_pos, val in eh_idx.items():
                eta_hat[inbox[b][i_pos]] = val
        else:
            w_b, acc_b, eh_b = act_cb(l, inbox[b])
            w[b] = w_b
            eta_hat.update(eh_b)
        for p in acc_b:
            status[p] = "ok"
        accepted.extend(acc_b)

    se, _, _ = air_cb(t.h, w)
    return Outcome(w=w, sent=sent, accepted=accepted, status=status, eta_hat=eta_hat, ctrl=ctrl, rx=rx, se=se)
