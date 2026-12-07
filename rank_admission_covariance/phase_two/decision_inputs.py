"""Causal rank features and first-order CPI interference moments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

PHASE_ONE = Path(__file__).resolve().parents[1] / "phase_one"
sys.path.insert(0, str(PHASE_ONE))
import rank_execution as phy


ACTIONS = len(phy.model.PATTERNS)
FEATURE_NAMES = (
    "effective_rate", "service_only_rate", "double_cpi_rate",
    "useful_dominant_power", "useful_secondary_power",
    "interference_small_eigenvalue", "interference_large_eigenvalue",
    "visible_interference_power", "reported_interference_power",
    "receive_sensitivity", "total_layers", "own_layers",
    "other_users_estimated_rate", "service_report_density", "accepted_cpi_edges",
    "history_service_power",
)


@dataclass(frozen=True)
class AdmissionObservation:
    nominal: np.ndarray             # [subband, action, UE], includes DL pilot deduction
    features: np.ndarray            # [subband, action, UE, feature]
    sigma_paired: np.ndarray        # [subband, action, UE], change relative to the same anchor
    sigma_independent: np.ndarray
    anchor: np.ndarray              # baseline action on each subband
    weak: int                       # selected by agreed closed-history service gain


def interference_sensitivity(own, covariance):
    """Minus d rate/d interference covariance for the two linear-MMSE layers."""
    layers = own.swapaxes(-1, -2)
    outer = phy.model.gram(layers[..., None])
    # Remove the layer being decoded, leaving the other desired layer and J.
    without_layer = covariance[..., None, :, :] + outer[..., ::-1, :, :]
    direction = (phy.model.inverse2(without_layer) @ layers[..., None])[..., 0]
    sinr = np.sum(layers.conj() * direction, axis=-1).real
    sensitivity = phy.model.gram(direction[..., None]) / ((1 + sinr) * np.log(2))[..., None, None]
    return sensitivity.sum(axis=-3)


def trace_real(value):
    return np.trace(value, axis1=-2, axis2=-1).real


def paired_moments(quadratic, linear, anchor):
    # Var(z^H A z + 2Re(z^H d))=||A||_F^2+2||d||^2 for proper CN(0,I).
    def variance(a, d):
        return (np.abs(a)**2).sum(axis=(-2, -1)) + 2 * (np.abs(d)**2).sum(axis=-1)

    coupled = variance(quadratic - quadratic[anchor], linear - linear[anchor])
    marginal = variance(quadratic, linear)
    independent = marginal + marginal[anchor]
    independent[anchor] = 0
    return np.sqrt(coupled), np.sqrt(independent)


def perturbation_maps(alpha, projection, weighted_field, cov, victim):
    """Return Hermitian quadratic and linear terms for the shared hidden field."""
    # alpha [action, Tx codeword across TRPs, stream]
    flat_cov = cov.reshape(-1, phy.RX, phy.RX)
    pos, = np.where(trace_real(flat_cov) > 1e-12)
    if not len(pos):
        return np.zeros((ACTIONS, 0, 0), complex), np.zeros((ACTIONS, 0), complex)
    val, vec = np.linalg.eigh(flat_cov[pos])
    root = vec * np.sqrt(np.maximum(val, 0))[..., None, :]
    # Do not include the desired UE's own columns.
    columns = np.arange(phy.STREAMS)
    interferers = columns[columns // phy.RX != victim]
    beam = alpha[:, pos][:, :, interferers]
    hidden = np.einsum("aps,prm->asrpm", beam, root).reshape(ACTIONS, len(interferers), phy.RX, -1)
    quadratic = np.einsum("asrm,arq,asqn->amn", hidden.conj(), projection, hidden, optimize=True)
    linear = np.einsum("asrm,asr->am", hidden.conj(), weighted_field[:, interferers], optimize=True)
    return quadratic, linear


def risk_features(fields, sensitivity, beta, reports, blocks, available, actions):
    paired = np.zeros((len(blocks), ACTIONS, phy.USERS))
    independent = np.zeros_like(paired)
    # Flatten sender and layer with the same order used by the precoder.
    visible = fields.swapaxes(-1, -2).reshape(len(fields), ACTIONS, phy.USERS, phy.STREAMS, phy.RX)
    weighted = sensitivity * available[:, :, None, None, None]
    for group, band in enumerate(blocks):
        mu = weighted[band].mean(axis=0)
        v = np.einsum("bavrq,bavsq->bavsr", weighted[band], visible[band]).mean(axis=0)
        alpha = beta[group].reshape(ACTIONS, -1, phy.STREAMS)
        for user in range(phy.USERS):
            quad, line = perturbation_maps(alpha, mu[:, user], v[:, user], reports[group, user], user)
            paired[group, :, user], independent[group, :, user] = paired_moments(quad, line, actions[group])
    return paired, independent


def make_observation(online, available, service_density, history_gain, iterations):
    """Admission inputs, constructed without the data-time channels or pilot noise."""
    blocks = online.blocks
    groups = np.repeat(np.arange(len(blocks)), [len(b) for b in blocks])
    reports = online.reports["2+2"]
    beams, anchor = phy.design_policy(online.visible, online.roles, reports, blocks, available, iterations)
    fields = phy.beam_fields(phy.flat_channel(online.visible)[:, None], beams[groups])
    own, known = phy.desired_and_interference(fields)
    beta, combined = phy.estimated_interference(beams, phy.packed_report(reports))
    combined = combined[groups]

    def average(values):
        return np.array([values[b].mean(axis=0) for b in blocks])

    def score(cov):
        return average(phy.model.rates(own, cov, "linear_mmse") * available[..., None])

    with_report = known + combined
    nominal = score(with_report)
    for n, pred in zip(anchor, nominal):
        # Match the original scorer's ordering up to floating-point ties.
        if pred[n].mean() < pred.mean(axis=-1).max() - 2e-10:
            raise ArithmeticError("Side-information score differs from Phase 1.")
    sensitivity = interference_sensitivity(own, with_report + phy.model.IDENTITY)
    signal_eigen = np.maximum(np.linalg.eigvalsh(phy.model.gram(own)), 0)
    int_eigen = np.maximum(np.linalg.eigvalsh(with_report), 0)
    other = (nominal.sum(axis=-1, keepdims=True) - nominal) / (phy.USERS - 1)
    values = (
        nominal, score(known), score(known + 2 * combined),
        average(np.log1p(signal_eigen[..., 1])), average(np.log1p(signal_eigen[..., 0])),
        average(np.log1p(int_eigen[..., 0])), average(np.log1p(int_eigen[..., 1])),
        average(np.log1p(np.maximum(trace_real(known), 0))),
        average(np.log1p(np.maximum(trace_real(combined), 0))),
        average(np.log1p(np.maximum(trace_real(sensitivity), 0))),
        phy.LAYERS[None, :, None], phy.model.PATTERNS[None, :, :], other,
        service_density[None, None, :], online.accepted.sum(axis=1)[None, None, :],
        np.log1p(history_gain)[None, None, :],
    )
    features = np.stack([np.broadcast_to(f, nominal.shape) for f in values], axis=-1)
    paired, independent = risk_features(fields, sensitivity, beta, reports, blocks, available, anchor)
    arrays = (nominal, features, paired, independent)
    if not all(np.isfinite(x).all() for x in arrays):
        raise ArithmeticError("Invalid admission observation.")
    return AdmissionObservation(*arrays, anchor, int(np.argmin(history_gain))), beams


def verify_moments():
    rng = np.random.default_rng(701258)
    n = 7
    m = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    m = m + phy.model.adjoint(m)
    d = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    forecast, independent = paired_moments(m, d, 0)
    z = (rng.normal(size=(120_000, n)) + 1j * rng.normal(size=(120_000, n))) / np.sqrt(2)
    y = np.einsum("sm,mn,sn->s", z.conj(), m[1] - m[0], z, optimize=True).real + 2 * (z.conj() @ (d[1] - d[0])).real
    observed = float(y.std())
    np.testing.assert_allclose(observed, forecast[1], rtol=.018)
    assert forecast[0] == independent[0] == 0
    paired_equal, independent_equal = paired_moments(np.repeat(m[:1], 2, axis=0), np.repeat(d[:1], 2, axis=0), 0)
    assert paired_equal[1] == 0 < independent_equal[1]
    h = rng.standard_normal((20, 2, 2)) + 1j * rng.standard_normal((20, 2, 2))
    h[:10, :, 1] = 0
    e = rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)
    cov = phy.model.gram(e) + .4 * np.eye(2)
    change = rng.standard_normal(e.shape) + 1j * rng.standard_normal(e.shape)
    change = change + phy.model.adjoint(change)
    eps = 1e-6
    forward = phy.model.rates(h, cov + eps * change, "linear_mmse")
    backward = phy.model.rates(h, cov - eps * change, "linear_mmse")
    measured = (forward - backward) / (2 * eps)
    predicted = -trace_real(interference_sensitivity(h, cov + np.eye(2)) @ change)
    np.testing.assert_allclose(measured, predicted, rtol=1e-7, atol=1e-8)
    return dict(finite_difference_max_abs=float(np.max(np.abs(measured - predicted))),
                coupled_sigma=float(forecast[1]), sampled_sigma=observed,
                independent_sigma=float(independent[1]), shared_identical_action_cancels=True)
