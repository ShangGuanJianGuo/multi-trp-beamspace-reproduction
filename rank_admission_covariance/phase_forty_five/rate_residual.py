"""Small rate residual models trained on complete, disjoint windows."""

import numpy as np


def features(table, context=None):
    location = table.mean(0)
    spread = np.ptp(table, axis=0)
    values = [np.ones_like(location), location / 10, np.log1p(location) / 3, spread / 3]
    if context is not None:
        values.append(context)
    return np.stack(values, axis=-1)


def rank_inputs(row):
    rank = row["rank"]
    other = (rank.sum(axis=-1, keepdims=True) - rank) / 6
    return features(row["forecast"], other)


def fit_blocks(blocks):
    dimension = blocks[0][0].shape[-1]
    regularizer = .015 * np.eye(dimension)
    regularizer[0, 0] = 1e-8
    left = regularizer * len(blocks)
    right = np.zeros(dimension)
    for a, b in blocks:
        left += a.T @ a / len(a)
        right += a.T @ b / len(a)
    return np.linalg.solve(left, right)


def fit(rows):
    layers = {0: [], 1: [], 2: []}
    sparse, wide, startup = [], [], []
    for row in rows:
        x = rank_inputs(row)
        y = row["received"] - row["forecast"].mean(0)
        rank = row["rank"]
        for expert in layers:
            valid = rank > 0 if expert == 0 else rank == expert
            if valid.any():
                layers[expert].append((x[valid], y[valid]))
        inputs = features(row["controls"])
        target = row["received_controls"] - row["controls"].mean(0)
        for kind, ids in ((sparse, [0, 2]), (wide, [1, 3])):
            kind.append((inputs[ids].reshape(-1, inputs.shape[-1]), target[ids].ravel()))
        before = row["received_prefix"] - row["prefix"].mean(0)
        startup.append((features(row["prefix"]), before))
    return dict(layer={k: fit_blocks(group) for k, group in layers.items()},
                sparse=fit_blocks(sparse), wide=fit_blocks(wide), startup=fit_blocks(startup))


def apply(row, model, specialists):
    rank = row["rank"]
    x = rank_inputs(row)
    correction = x @ model["layer"][0]
    if specialists:
        for k in (1, 2):
            select = rank == k
            correction[select] = x[select] @ model["layer"][k]
    table = np.where(rank[None] > 0, np.maximum(row["forecast"] + correction[None], 0), 0)
    design = features(row["controls"])
    equation = np.stack([model[k] for k in ("sparse", "wide", "sparse", "wide")])
    reference = np.maximum(row["controls"] + np.einsum("fud,fd->fu", design, equation)[None], 0)
    prefix = np.maximum(row["prefix"] + (features(row["prefix"]) @ model["startup"])[None], 0)
    return table, prefix, reference


def margins(row, predicted):
    table, prefix, reference = predicted
    factor = float(row["share"]) / table.shape[2]
    error = table - row["received"][None]
    early = prefix - row["received_prefix"][None]
    # Bound each candidate choice before the selector chooses any of them.
    local = factor * error.max(1).sum(1)
    mean = factor * error.mean(-1).max(1).sum(1)
    missing = row["received_controls"].max(0) - reference.max(1)
    peers = np.arange(len(row["received_prefix"])) != int(row["weak"])
    peer_margin = (early + local + .9 * missing)[:, peers].max()
    mean_margin = early.mean(1) + mean + row["received_controls"].mean(1).max() - reference.mean(2).max(1)
    return np.maximum(np.array([peer_margin, mean_margin.max()]), 0)


def reserve(rows, model):
    errors = np.stack([margins(row, apply(row, model, True)) for row in rows])
    return np.quantile(errors, .90, axis=0, method="higher")
