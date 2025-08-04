"""Simplified iLQ game solver for two pedestrians.

This module demonstrates a minimal iterative linear--quadratic (iLQ) style
update for two agents modeled as point masses moving in the plane.  Each
pedestrian chooses planar velocity controls to maximise a utility consisting of
three terms:

* goal-reaching reward (quadratic in position error),
* proximity penalty that discourages getting too close to the other pedestrian,
* quadratic control effort penalty.

The utility is expressed symbolically with SymPy so that gradients and Hessians
can be evaluated for an iLQ-style Newton update of the control inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp


@dataclass
class Weights:
    """Weights used in the utility function."""

    goal: float = 1.0
    proximity: float = 1.0
    control: float = 0.1
    eps: float = 1e-3


def simulate_dynamics(x0: np.ndarray, u_seq: np.ndarray, dt: float) -> np.ndarray:
    """Roll out the discrete-time dynamics.

    Args:
        x0: Initial state ``[x1, y1, x2, y2]``.
        u_seq: Sequence of controls of shape ``(T, 4)`` where each control is
            ``[vx1, vy1, vx2, vy2]``.
        dt: Time step.

    Returns:
        Array of states of shape ``(T + 1, 4)`` including ``x0``.
    """

    xs = [np.asarray(x0, dtype=float)]
    for u in u_seq:
        xs.append(xs[-1] + dt * u)
    return np.stack(xs, axis=0)


def _symbolic_derivatives() -> Tuple[Callable, Callable, Callable, Callable]:
    """Create symbolic gradients and Hessians for the utilities.

    Returns:
        Functions ``grad1, hess1, grad2, hess2`` evaluating the gradient and
        Hessian of each player's utility with respect to their own control.
    """

    x1, y1, x2, y2 = sp.symbols("x1 y1 x2 y2")
    vx1, vy1, vx2, vy2 = sp.symbols("vx1 vy1 vx2 vy2")
    dt = sp.symbols("dt")
    g1x, g1y, g2x, g2y = sp.symbols("g1x g1y g2x g2y")
    w_goal, w_prox, w_ctrl, eps = sp.symbols("w_goal w_prox w_ctrl eps")

    # Next state after applying controls for one step.
    x1n = x1 + dt * vx1
    y1n = y1 + dt * vy1
    x2n = x2 + dt * vx2
    y2n = y2 + dt * vy2

    dist1 = (x1n - g1x) ** 2 + (y1n - g1y) ** 2
    dist2 = (x2n - g2x) ** 2 + (y2n - g2y) ** 2
    proximity = (x1n - x2n) ** 2 + (y1n - y2n) ** 2

    g1 = -w_goal * dist1 - w_ctrl * (vx1**2 + vy1**2) - w_prox / (proximity + eps)
    g2 = -w_goal * dist2 - w_ctrl * (vx2**2 + vy2**2) - w_prox / (proximity + eps)

    state = sp.Matrix([x1, y1, x2, y2])
    control = sp.Matrix([vx1, vy1, vx2, vy2])

    grad1 = sp.Matrix([sp.diff(g1, vx1), sp.diff(g1, vy1)])
    hess1 = sp.hessian(g1, (vx1, vy1))
    grad2 = sp.Matrix([sp.diff(g2, vx2), sp.diff(g2, vy2)])
    hess2 = sp.hessian(g2, (vx2, vy2))

    symbols = (state, control, g1x, g1y, g2x, g2y, w_goal, w_prox, w_ctrl, eps, dt)
    grad1_fn = sp.lambdify(symbols, grad1, "numpy")
    hess1_fn = sp.lambdify(symbols, hess1, "numpy")
    grad2_fn = sp.lambdify(symbols, grad2, "numpy")
    hess2_fn = sp.lambdify(symbols, hess2, "numpy")
    return grad1_fn, hess1_fn, grad2_fn, hess2_fn


GRAD1, HESS1, GRAD2, HESS2 = _symbolic_derivatives()


def ilq_update(
    x_nominal: np.ndarray,
    u_nominal: np.ndarray,
    goals: Tuple[np.ndarray, np.ndarray],
    dt: float,
    weights: Weights,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform a single iLQ-style control update.

    Args:
        x_nominal: Nominal state trajectory ``(T + 1, 4)``.
        u_nominal: Nominal control sequence ``(T, 4)``.
        goals: Tuple of goal positions ``(g1, g2)`` for each pedestrian.
        dt: Time step.
        weights: Weights for the utility function.

    Returns:
        Tuple ``(x_new, u_new)`` with the updated controls and resulting
        trajectory.
    """

    g1, g2 = goals
    w = weights
    u_new = u_nominal.copy()

    for t in range(u_nominal.shape[0]):
        state = x_nominal[t]
        control = u_nominal[t]
        args = (
            state,
            control,
            g1[0],
            g1[1],
            g2[0],
            g2[1],
            w.goal,
            w.proximity,
            w.control,
            w.eps,
            dt,
        )
        g1_grad = np.array(GRAD1(*args), dtype=float).reshape(2)
        g1_hess = np.array(HESS1(*args), dtype=float)
        g2_grad = np.array(GRAD2(*args), dtype=float).reshape(2)
        g2_hess = np.array(HESS2(*args), dtype=float)

        # Newton step to maximise utility for each player.
        try:
            delta1 = -np.linalg.solve(g1_hess, g1_grad)
            delta2 = -np.linalg.solve(g2_hess, g2_grad)
        except np.linalg.LinAlgError:
            delta1 = np.zeros(2)
            delta2 = np.zeros(2)

        u_new[t, :2] += delta1
        u_new[t, 2:] += delta2

    x_new = simulate_dynamics(x_nominal[0], u_new, dt)
    return x_new, u_new


def plot_trajectories(xs: np.ndarray) -> None:
    """Plot the trajectories of both pedestrians."""

    plt.plot(xs[:, 0], xs[:, 1], label="pedestrian 1")
    plt.plot(xs[:, 2], xs[:, 3], label="pedestrian 2")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.legend()
    plt.show()


__all__ = [
    "Weights",
    "simulate_dynamics",
    "ilq_update",
    "plot_trajectories",
]

