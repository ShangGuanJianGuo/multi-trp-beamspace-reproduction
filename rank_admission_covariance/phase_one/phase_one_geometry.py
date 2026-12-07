"""Frequency-selective extension of the preliminary geometric ray model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as model


@dataclass(frozen=True)
class RayScene:
    archive: np.ndarray       # [past, UE, TRP, Rx, Tx, RB], unit data-noise normalization
    acquisition: np.ndarray   # [UE, TRP, Rx, Tx, RB]
    data: np.ndarray | None   # [slot, UE, TRP, Rx, Tx, RB]
    positions_m: np.ndarray
    pathloss_db: np.ndarray
    speeds_mps: np.ndarray


def ray_scene(seed, layout, protocol, include_data=True):
    settings = protocol["geometry"]
    grid = protocol["grid"]
    rng = np.random.default_rng(seed)
    side = settings["spacing_m"]
    sites = np.array(((0, 0), (side, 0), (0, side), (side, side)))
    if layout == "uniform":
        pos = rng.uniform(10.0, side - 10.0, (model.USERS, 2))
    elif layout == "central":
        pos = rng.uniform(0.32 * side, 0.68 * side, (model.USERS, 2))
    else:
        raise ValueError(layout)
    relative = pos[:, None] - sites
    d2 = np.linalg.norm(relative, axis=-1)
    dz = 8.5
    d3 = np.hypot(d2, dz)
    carrier = settings["carrier_ghz"]
    fc = carrier * 1e9
    bp = 4 * 9 * 0.5 * fc / model.LIGHT_SPEED
    los_prob = np.minimum(18 / d2, 1) * (1 - np.exp(-d2 / 36)) + np.exp(-d2 / 36)
    los = rng.random(d2.shape) < los_prob
    loss_los = np.where(
        d2 <= bp,
        32.4 + 21 * np.log10(d3) + 20 * np.log10(carrier),
        32.4 + 40 * np.log10(d3) + 20 * np.log10(carrier) - 9.5 * np.log10(bp**2 + dz**2),
    )
    loss_nlos = np.maximum(loss_los, 35.3 * np.log10(d3) + 22.4 + 21.3 * np.log10(carrier))
    loss = np.where(los, loss_los, loss_nlos) + np.where(los, 4, 7.82) * rng.standard_normal(los.shape)
    rb_spacing = 12 * grid["subcarrier_spacing_hz"]
    noise_dbm = -174 + 10 * np.log10(rb_spacing * grid["rbs"]) + model.Config.noise_figure_db
    snr = 10 ** ((settings["tx_dbm"] - loss - noise_dbm) / 10)

    paths = model.Config.scatter_paths + 1
    shape = (*loss.shape, paths)
    az = np.arctan2(relative[..., 1], relative[..., 0])
    el = np.arctan2(-dz, d2)
    tx_az = az[..., None] + np.deg2rad(np.where(los, 12, 25)[..., None] * rng.standard_normal(shape))
    rx_az = az[..., None] + np.pi + np.deg2rad(np.where(los, 24, 48)[..., None] * rng.standard_normal(shape))
    tx_el = el[..., None] + np.deg2rad(7 * rng.standard_normal(shape))
    rx_el = -el[..., None] + np.deg2rad(11 * rng.standard_normal(shape))
    tx_az[..., 0], rx_az[..., 0] = az, az + np.pi
    tx_el[..., 0], rx_el[..., 0] = el, -el
    tx_ray = model.directions(tx_az, tx_el)
    rx_ray = model.directions(rx_az, rx_el)
    delay = rng.exponential(np.where(los, 35e-9, 85e-9)[..., None], shape)
    delay[..., 0] = 0.0
    scatter = np.exp(-delay[..., 1:] / np.where(los, 45e-9, 105e-9)[..., None])
    scatter *= 10 ** (0.3 * rng.standard_normal(scatter.shape))
    scatter /= scatter.sum(axis=-1, keepdims=True)
    rician = np.where(los, 10 ** (rng.normal(7.0, 3.0, los.shape) / 10), 0)
    share = rician / (1 + rician)
    power = np.concatenate((share[..., None], (1 - share[..., None]) * scatter), axis=-1)
    antenna_xy = (np.indices((4, 8)).reshape(2, model.TX).T - np.array((1.5, 3.5))) / 2
    transmit = np.exp(2j * np.pi * (tx_ray[..., :2] @ antenna_xy.T))
    orientation = rng.uniform(-np.pi, np.pi, model.USERS)
    axis = model.directions(orientation, np.zeros(model.USERS))
    receive = np.exp(2j * np.pi * np.einsum("vlpa,va->vlp", rx_ray, axis)[..., None] * np.array((-.25, .25)))
    speed = rng.uniform(*settings["speed_mps"], model.USERS)
    motion = speed[:, None] * model.directions(rng.uniform(-np.pi, np.pi, model.USERS), np.zeros(model.USERS))
    doppler = -np.einsum("vlpa,va->vlp", rx_ray, motion) * fc / model.LIGHT_SPEED
    phase = rng.uniform(-np.pi, np.pi, shape)
    phase[..., 0] = 0.0
    # Coarse propagation delays are assumed compensated on the OFDM grid.
    # Keep physical carrier phase and a frequency slope set by each excess delay.
    phase -= 2 * np.pi * fc * (d3[..., None] / model.LIGHT_SPEED + delay)
    bins = (np.arange(grid["rbs"]) - (grid["rbs"] - 1) / 2) * rb_spacing
    frequency = np.exp(-2j * np.pi * delay[..., None] * bins)
    interval_s = grid["slot_ms"] * grid["slots_per_csi_interval"] / 1000
    past_t = np.arange(-grid["history_snapshots"], 0) * interval_s
    data_t = np.arange(1, grid["slots_per_csi_interval"] + 1) * grid["slot_ms"] / 1000
    times = np.concatenate((past_t, [0.0], data_t if include_data else []))
    gains = np.sqrt(snr[..., None] * power) * np.exp(1j * (phase + 2 * np.pi * times[:, None, None, None] * doppler))
    field = np.einsum("tvlp,vlpr,vlpn,vlpb->tvlrnb", gains, receive, transmit.conj(), frequency, optimize=True)
    field = field.astype(np.complex64)
    arch_end = len(past_t)
    return RayScene(field[:arch_end], field[arch_end], field[arch_end + 1:] if include_data else None,
                    pos, loss, speed)


def circular_noise(rng, shape, variance):
    raw = rng.standard_normal((*shape, 2), dtype=np.float32)
    return ((raw[..., 0] + 1j * raw[..., 1]) * np.sqrt(variance / 2)).astype(np.complex64)
