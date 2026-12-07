"""Target one of the two residual pilot directions using arrived history."""

from types import SimpleNamespace

import numpy as np

from guard_frontier import source, ladder
from basis_codec import anchors, candidate_index, decode_basis, encode_indices, orthogonal_part
import virtual_guard as guard
from retained_history import references
from study import read_json


def adjoint(value):
    return value.conj().swapaxes(-2, -1)


def target_basis(observed, history):
    ctx = observed.ctx
    ref = observed.ref
    roles = ctx.online.roles
    book = ladder.physical.BOOK
    prior = guard.native_prior(observed, history)
    channel = prior[0][ctx.blocks]
    fields = np.einsum("brulxt,blts->bruxs", channel, ref, optimize=True)
    users = np.arange(roles.shape[0])
    weak_columns = slice(2 * ctx.weak, 2 * ctx.weak + 2)
    energy = (abs(fields) ** 2).sum(axis=-2)
    interference = (energy * (np.arange(fields.shape[-1]) // 2 != users[:, None])).sum(-1)
    fraction = (energy[..., weak_columns].sum(-1) / (2 + interference)).mean(axis=(0, 1))
    fraction[ctx.weak] = -np.inf
    victim = int(fraction.argmax())
    sources = np.arange(fields.shape[-1]) // 2 != victim
    external = fields[:, :, victim][..., sources]
    covariance = np.eye(2) + external @ adjoint(external)
    initial = anchors(ref, roles, book)
    codes = []
    for station, roots in enumerate(initial):
        width = roots.shape[-1]
        if width == 0:
            continue
        wanted = channel[:, :, victim, station]
        metric = (adjoint(wanted) @ np.linalg.solve(covariance, wanted)).mean(1)
        for b, root in enumerate(roots):
            old = observed.modes[station][b, :, width]
            kept = candidate_index(book, np.outer(old, old.conj()), root)
            mode = orthogonal_part(book[:, kept], root)
            assert mode is not None and abs(np.vdot(mode, old)) >= 1 - 1e-9
            basis = np.column_stack((root, mode))
            second = candidate_index(book, metric[b], basis)
            assert orthogonal_part(book[:, second], basis) is not None
            codes.extend((kept, second))
    packet = encode_indices(codes, 30)
    variant = decode_basis(ref, roles, book, packet)
    assert len(packet) * 8 == 240
    for old, new, width in zip(observed.modes, variant, observed.widths):
        assert new.shape == old.shape
        np.testing.assert_allclose(new[..., :width], old[..., :width], atol=1e-11, rtol=0)
    return victim, variant, packet


def encoded_observation(template, modes, snapshot, basis_bits):
    sizes = read_json(ladder.stagger.PROTOCOL)["packets"]
    roots = [q[..., :m] for q, m in zip(modes, template.widths)]
    residuals = [q[..., m:] for q, m in zip(modes, template.widths)]
    halves = roots, residuals
    reports = tuple(
        ladder.stagger.packet(snapshot, span, template.ctx, 0, 2, sizes[key], bits)
        for span, key, bits in zip(halves, ("reference_bytes", "residual_bytes"), (0, basis_bits))
    )
    return SimpleNamespace(**{
        **vars(template), "modes": modes, "halves": halves, "messages": reports,
    })


def predicted_reference(case, native, plan, pilot):
    """Evaluate a virtual reference using its own pilot cost and two dispatch times."""
    ctx = case.ctx
    radios = read_json(ladder.physical.PROTO)["physical_scope"]
    per_slot = radios["symbols_per_slot"] * radios["re_per_symbol"]
    intervals = ((0, 1, case.ref), (1, 2, case.ref), (2, 3, plan[0][0]), (3, 8, plan[1][0]))
    steps = []
    for a, b, wave in intervals:
        raw = source.earlier.evaluate_rates(wave[None], source.earlier.flatten(native, a, b, ctx), ctx)
        weight = ((b - a) * case.post - (pilot / per_slot if a == 0 else 0)) / 8
        steps.append(weight * raw[:, 0].mean(1))
    return sum(steps)


class VirtualReport:
    """A modeled control input derived from the actual decoded observations."""

    acquired = 0

    def __init__(self, centers):
        self.centers = centers

    def decode(self, tick, span, blocks, shape):
        if tick < 2:
            raise ValueError("The projected reports have not arrived.")
        return self.centers


def shadow_controls(observed, original_modes, four, eight, modal, pilot):
    """Model the four original controls using only the targeted packet and history."""
    past = [guard.native_prior(observed, history) for history in (four, eight)]
    native = guard.complete_fields(observed, past[1], modal)
    results = []
    for archive, native_prior in zip((four, eight), past):
        substitute = guard.virtual_observation(observed, native_prior)
        left = [q[..., :m] for q, m in zip(original_modes, observed.widths)]
        right = [q[..., m:] for q, m in zip(original_modes, observed.widths)]
        halves = left, right
        synthetic = tuple(VirtualReport(ladder.band_centers(substitute, q, observed.ctx.blocks)) for q in halves)
        shadow = SimpleNamespace(**{**vars(observed), "modes": original_modes, "halves": halves,
                                    "messages": synthetic, "sampled": substitute})
        sparse, wide, _ = references(shadow, archive)
        results.extend((predicted_reference(shadow, native, sparse, pilot),
                        predicted_reference(shadow, native, wide, 128)))
    return np.stack(results, axis=1)
