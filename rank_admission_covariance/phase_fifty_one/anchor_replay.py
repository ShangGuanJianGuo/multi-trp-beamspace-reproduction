"""Rebuild requested Phase 45 anchors without solving unrelated rank patterns."""

import numpy as np

from guard_frontier import source, ladder
from projected_csi import permitted, transmit
from rate_constrained import constrained_start


def sparse_incumbents(case, archive):
    clock = (0, 1, 3, 4, 8)
    silent = np.zeros(case.sample_0.shape, dtype=complex)
    visibility = np.zeros_like(case.ctx.online.roles)
    forecast = ladder.physical.forecast(archive, silent, visibility, case.scale, np.asarray(clock) / 8)["pencil"]
    history = dict(zip(clock, forecast))
    waves = []
    for arrival, targets in ((2, (3, 3)), (3, (4, 8))):
        estimate = ladder.project_reports(case.ctx, case.scale, archive, case.halves, case.messages,
                                          case.widths, arrival, targets, history, case.sample_0.shape)
        wave, _ = ladder.timing.solve(case.ctx, case.modes, case.ref, estimate)
        waves.append(wave)
    return waves


class AnchorReplay:
    def __init__(self, case, ledger):
        self.case = case
        self.ledger = ledger
        self.bands = np.arange(len(case.ctx.blocks))
        self.share = 6 * case.post / 8
        archive = source.prior.extended_archive(case)
        observed = source.observed(case, archive)
        forecast, _ = source.history.four.predict(observed, ladder)
        self.model = source.earlier.flatten(forecast, 2, 8, case.ctx)
        self.incumbents = sparse_incumbents(observed, archive)
        self.wire = [np.ascontiguousarray(q, dtype="<c8") for q in case.modes]
        self.reference = ladder.coordinates(case.ref, case.modes)
        self.peak = ladder.energy(self.reference)
        self.support = permitted(case.ctx, case.modes)
        self.available = np.ones(self.model[0].shape[:2])
        self.base = None
        self.labels = None
        self.cache = {}
        self.core_count = 158
        self.with_muted = 286
        assert ledger["rank"].shape[0] == 288

    def positive(self, index):
        case = self.case
        if self.base is None:
            self.base, self.labels = source.earlier.make_bank(
                self.model, case.ctx, case.modes, case.ref, self.incumbents, False
            )
        if index < len(self.base):
            return self.base[index]
        rank = self.ledger["rank"][index, 0]
        remaining = self.core_count - len(self.base)
        return self.restricted(rank, index >= len(self.base) + remaining // 2, True)

    def restricted(self, rank, refine, positive):
        active = (np.arange(2) < rank[:, None]).ravel()
        mask = self.support & active[None, None, None, :]
        masked = np.where(mask, self.reference, 0)
        energy = ladder.energy(masked)
        if positive:
            scale = self.peak / np.maximum(energy, 1e-20)
        else:
            scale = np.divide(self.peak, energy, out=np.zeros_like(energy), where=energy > 1e-20)
        anchor = masked * np.sqrt(scale)[..., None, None]
        if refine:
            warm = []
            if positive:
                matches = self.base[(self.labels[:, 0] == rank).all(1)]
                warm.extend(ladder.coordinates(w, self.case.modes) for w in matches)
            anchor, _ = constrained_start(self.model, self.available, anchor, warm, mask,
                                          self.case.ctx.weak, iterations=16)
        return transmit(anchor, self.case.modes)

    def power_adjusted(self, index):
        case = self.case
        n = self.with_muted
        refs = self.ledger["controls"]
        compared = refs[:, 2:3] if index == n else refs
        inputs = dict(energy=self.ledger["energy"][:n], cap=case.cap, weak=case.ctx.weak, share=self.share)
        option, _, _ = source.select(inputs, (self.ledger["forecast"][:, :n], self.ledger["prefix"], compared))
        if option is None:
            option = np.zeros_like(self.bands)
        anchor, ranks, _ = self.anchor(option)
        np.testing.assert_array_equal(ranks, self.ledger["rank"][index])
        updated = source.improve(anchor, self.model, case.cap, self.share, case.ctx.weak)
        return transmit(updated, case.modes)

    def candidate(self, index):
        if index not in self.cache:
            if index < self.core_count:
                wave = self.positive(index)
            elif index < self.with_muted:
                rank = self.ledger["rank"][index, 0]
                wave = self.restricted(rank, (index - self.core_count) % 2 == 1, False)
            else:
                wave = self.power_adjusted(index)
            packet = ladder.compact_coefficients(wave, self.case.modes).astype("<c8")
            snapped = ladder.physical_wave(packet, self.wire, self.case.cap)
            np.testing.assert_allclose(ladder.energy(snapped), self.ledger["energy"][index], rtol=0, atol=4e-7)
            self.cache[index] = (snapped, packet)
        return self.cache[index]

    def anchor(self, choice):
        candidates = [self.candidate(int(index)) for index in choice]
        wave = np.stack([entry[0][b] for b, entry in enumerate(candidates)])
        packed = np.stack([entry[1][b] for b, entry in enumerate(candidates)])
        ranks = self.ledger["rank"][choice, self.bands]
        ladder.previous.check_waves(wave[None], ranks[None], self.case.ctx)
        coordinates = ladder.coordinates(wave, self.case.modes)
        forecast = source.earlier.evaluate_rates(coordinates[None], self.model, self.case.ctx)[:, 0]
        np.testing.assert_allclose(forecast, self.ledger["forecast"][:, choice, self.bands], rtol=0, atol=4e-7)
        return coordinates, ranks, packed

    def receive_anchor(self, packed, ranks):
        picks = np.zeros(len(self.bands), dtype=int)
        return source.prior.groups.score(self.case, self.wire, packed[None], ranks[None], picks)
