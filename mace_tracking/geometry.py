"""Finite wire residuals for rough longitudinal fitting."""

import numpy as np


def distances(circle, longitudinal, arc, geometry, return_phi=False):
    """Coarse global search followed by safeguarded vectorized Newton steps."""
    cx, cy, radius = circle
    z0, pitch = longitudinal
    origin, span = arc
    geo = np.asarray(geometry, dtype=float)
    center = np.c_[geo[:, :2], np.zeros(len(geo))]
    direction = geo[:, 2:5]
    half = geo[:, 5] / 2

    def calculate(phi):
        q = np.stack(
            [
                cx + radius * np.cos(phi),
                cy + radius * np.sin(phi),
                z0 + pitch * (phi - origin),
            ],
            axis=-1,
        )
        along = np.sum((q - center[:, None, :]) * direction[:, None, :], axis=-1)
        delta = (
            q
            - center[:, None, :]
            - np.clip(along, -half[:, None], half[:, None])[..., None]
            * direction[:, None, :]
        )
        return delta, along

    grid = np.broadcast_to(np.linspace(origin, origin + span, 65), (len(geo), 65))
    delta, _ = calculate(grid)
    best = np.argsort((delta * delta).sum(-1), axis=1)[:, :3]
    phi = np.take_along_axis(grid, best, axis=1).copy()
    for _ in range(12):
        delta, along = calculate(phi)
        velocity = np.stack(
            [-radius * np.sin(phi), radius * np.cos(phi), np.full_like(phi, pitch)],
            axis=-1,
        )
        acceleration = np.stack(
            [-radius * np.cos(phi), -radius * np.sin(phi), np.zeros_like(phi)], axis=-1
        )
        inside = (np.abs(along) < half[:, None])[..., None]
        unit = direction[:, None, :]
        velocity = (
            velocity - inside * np.sum(velocity * unit, axis=-1)[..., None] * unit
        )
        acceleration = (
            acceleration
            - inside * np.sum(acceleration * unit, axis=-1)[..., None] * unit
        )
        grad = (delta * velocity).sum(-1)
        hess = (velocity * velocity).sum(-1) + (delta * acceleration).sum(-1)
        step = np.clip(grad / np.maximum(hess, 1e-6), -0.2, 0.2)
        old = (delta * delta).sum(-1)
        for _ in range(5):
            trial = np.clip(phi - step, origin, origin + span)
            dd, _ = calculate(trial)
            bad = (dd * dd).sum(-1) > old
            step = np.where(bad, step * 0.5, step)
        trial = np.clip(phi - step, origin, origin + span)
        dd, _ = calculate(trial)
        phi = np.where((dd * dd).sum(-1) <= old, trial, phi)
    delta, _ = calculate(phi)
    squared = (delta * delta).sum(-1)
    choice = squared.argmin(1)
    result = np.sqrt(squared[np.arange(len(geo)), choice])
    return (result, phi[np.arange(len(geo)), choice]) if return_phi else result
