"""Evaluate selected rank vectors using the existing two-timescale observations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
PHASE_TWO = ROOT.parent / "phase_two"
sys.path.insert(0, str(PHASE_TWO))
from collect_candidates import acquisition_resources, execute, make_inputs, phy, wire_digest
from decision_inputs import FEATURE_NAMES, interference_sensitivity, trace_real


PATTERNS = phy.model.PATTERNS
PROBE = int(np.flatnonzero(np.all(PATTERNS == 2, axis=1))[0])


@dataclass
class PrecodingContext:
    online: phy.ChannelInputs
    availability: np.ndarray
    service_density: np.ndarray
    history_gain: np.ndarray
    iterations: int
    resource_ledger: dict

    def __post_init__(self):
        self.blocks = np.stack(self.online.blocks)
        self.centers = self.online.visible[self.blocks[:, self.blocks.shape[1] // 2]]
        self.visible = phy.flat_channel(self.online.visible)
        self.packed = phy.packed_report(self.online.reports["2+2"])
        self.quotas = phy.model.beam_power_quotas(self.online.roles)

    @property
    def weak(self):
        return int(np.argmin(self.history_gain))


def prepare(seed, layout, config, upstream, recoverer, *, include_data):
    inputs = make_inputs(seed, layout, config, upstream, include_data=include_data)
    result = execute(inputs, upstream, recoverer)
    online = phy.closed_history_cpi(inputs, result, upstream, config)
    ledger, reserved = acquisition_resources(upstream, inputs, config)
    available = phy.dl_availability(config, reserved)
    gain = (online.roles * (np.abs(inputs.history)**2).sum(axis=(0, 3, 4, 5))).sum(axis=1)
    density = result.stage2.plan.feedback_masks.mean(axis=(-2, -1)).sum(axis=1) / online.roles.sum(axis=1)
    context = PrecodingContext(online, available, density, gain, config["execution"]["precoder_iterations"], ledger)
    return context, inputs


def objective_and_gradient(channel, beam, packed):
    """One band and one rank per batch row, with the existing log-det objective."""
    fields = phy.beam_fields(channel, beam)
    own, known = phy.desired_and_interference(fields)
    beta, cpi = phy.estimated_interference(beam[:, None], packed)
    noise = known + cpi[:, 0] + phy.model.IDENTITY
    total = noise + phy.model.gram(own)
    utility = np.log(phy.model.det2(total) / phy.model.det2(noise)).sum(axis=-1)
    noise_inverse = phy.model.inverse2(noise)
    marginal = phy.model.inverse2(total) - noise_inverse
    direction = marginal[..., None, :, :] @ fields
    direction[..., phy.INDICES, phy.INDICES, :, :] += noise_inverse @ own
    direction = direction.swapaxes(-3, -2).reshape(len(beam), phy.USERS * phy.RX, phy.STREAMS)
    visible_gradient = (phy.model.adjoint(channel) @ direction).reshape(beam.shape)
    weight = (marginal.swapaxes(-1, -2).reshape(len(beam), 1, -1)
              @ packed.swapaxes(-1, -2)).real.reshape(*beam.shape[:-1])
    cpi_gradient = phy.model.DFT @ (beta[:, 0] * weight[..., None])
    return utility, visible_gradient + cpi_gradient


class CandidateSolver:
    def __init__(self, context):
        self.context = context
        self.initial = [
            phy.model.initial_beams(SimpleNamespace(visible=h, roles=context.online.roles), context.quotas)
            for h in context.centers
        ]

    def solve(self, bands, ranks):
        """Apply Phase 1's projected ascent to precisely the requested rank vectors."""
        ctx = self.context
        quotas = ctx.quotas[ranks]
        beam = np.stack([self.initial[b][r] for b, r in zip(bands, ranks, strict=True)])
        channel = phy.flat_channel(ctx.centers[bands])
        packed = ctx.packed[bands]
        def value(candidate):
            return phy.objective(channel, candidate[:, None], packed)[:, 0]

        start = value(beam)
        steps = np.full(len(beam), .4)
        total_norm = np.sqrt(quotas.sum(axis=(1, 2)))
        for _ in range(ctx.iterations):
            utility, gradient = objective_and_gradient(channel, beam, packed)
            radial = (beam.conj() * gradient).sum(axis=-2).real
            radial = np.divide(radial, quotas, out=np.zeros_like(radial), where=quotas > 0)
            tangent = (gradient - beam * radial[..., None, :]) * (quotas > 0)[..., None, :]
            size = np.linalg.norm(tangent.reshape(len(beam), -1), axis=-1)
            scale = np.divide(total_norm, size, where=size > 1e-12, out=np.zeros_like(size))
            direction = tangent * scale[..., None, None, None]
            accepted = size <= 1e-12
            result = beam.copy()
            for _ in range(10):
                if np.all(accepted):
                    break
                trial = phy.model.power_project(beam + steps[..., None, None, None] * direction, quotas)
                take = (~accepted) & (value(trial) >= utility)
                result[take] = trial[take]
                accepted |= take
                steps[~accepted] *= .5
            beam = result
            steps = np.minimum(steps * 1.4, .6)
        if np.any(value(beam) < start - 1e-9):
            raise AssertionError("A precoding update reduced the objective.")
        np.testing.assert_allclose((np.abs(beam)**2).sum(axis=-2), quotas, rtol=1e-10, atol=1e-11)
        return beam


def projected_nominal(context, probe):
    """Try every layer mask on one set of beam directions, adjusting the layer powers."""
    repetitions = np.repeat(2 / PATTERNS, phy.RX, axis=-1)
    gain = np.sqrt(repetitions) * phy.ACTIVE
    scaled = probe[:, None] * gain[None, :, None, None, :]
    rb_bands = np.arange(len(context.blocks)).repeat(context.blocks.shape[1])
    own, known = phy.desired_and_interference(
        phy.beam_fields(context.visible[:, None], scaled[rb_bands]))
    _, cpi = phy.estimated_interference(scaled, context.packed)
    rates = phy.model.rates(own, known + cpi[rb_bands], "linear_mmse")
    return (rates * context.availability[..., None])[context.blocks].mean(axis=1)


def forecasts(context, bands, ranks, beams):
    """Return the same per-candidate features as Phase 2 on a sparse list of indices."""
    rb = context.blocks[bands]
    fields = phy.beam_fields(context.visible[rb], beams[:, None])
    own, known = phy.desired_and_interference(fields)
    _, cpi = phy.estimated_interference(beams[:, None], context.packed[bands])
    cpi = cpi[:, 0, None]
    interference = known + cpi
    available = context.availability[rb, ranks[:, None]]

    def score(covariance):
        return (phy.model.rates(own, covariance, "linear_mmse") * available[..., None]).mean(axis=1)

    nominal = score(interference)
    sensitivity = interference_sensitivity(own, interference + phy.model.IDENTITY)
    signal_eigen = np.maximum(np.linalg.eigvalsh(phy.model.gram(own)), 0)
    int_eigen = np.maximum(np.linalg.eigvalsh(interference), 0)
    per_ue_shape = nominal.shape
    columns = (
        nominal, score(known), score(known + 2 * cpi),
        np.log1p(signal_eigen[..., 1]).mean(axis=1),
        np.log1p(signal_eigen[..., 0]).mean(axis=1),
        np.log1p(int_eigen[..., 0]).mean(axis=1),
        np.log1p(int_eigen[..., 1]).mean(axis=1),
        np.log1p(np.maximum(trace_real(known), 0)).mean(axis=1),
        np.log1p(np.maximum(trace_real(cpi[:, 0]), 0)),
        np.log1p(np.maximum(trace_real(sensitivity), 0)).mean(axis=1),
        phy.LAYERS[ranks, None], PATTERNS[ranks],
        (nominal.sum(axis=-1, keepdims=True) - nominal) / (phy.USERS - 1),
        context.service_density[None], context.online.accepted.sum(axis=1)[None],
        np.log1p(context.history_gain)[None],
    )
    features = np.stack([np.broadcast_to(v, per_ue_shape) for v in columns], axis=-1)
    if features.shape[-1] != len(FEATURE_NAMES) or not np.isfinite(features).all():
        raise ArithmeticError("Invalid rank features.")
    return nominal, features


def full_forecasts(context):
    """The existing full iterative reference, used to generate offline comparisons."""
    shape = (len(context.blocks), len(PATTERNS))
    beams = phy.optimize(context.centers, context.online.roles, context.online.reports["2+2"], context.iterations)
    bands, ranks = np.indices(shape).reshape(2, -1)
    nominal, features = forecasts(context, bands, ranks, beams[bands, ranks])
    return nominal.reshape(*shape, phy.USERS), features.reshape(*shape, phy.USERS, -1), beams


def feedback_record(context):
    report = context.online.packets["2+2"]
    return dict(cpi_bits=np.array(40 * len(report)), cpi_digest=np.array(wire_digest(report)),
                accepted_edges=context.online.accepted, roles=context.online.roles, weak=np.array(context.weak))
