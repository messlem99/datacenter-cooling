"""Bounded nonlinear receding-horizon optimization."""

from dataclasses import dataclass
from math import exp

from .model import fan_power_w


@dataclass(frozen=True)
class Tuning:
    energy_weight: float = 0.70
    tracking_target_c: float = 37.25
    move_weight: float = 0.35
    terminal_weight: float = 4.0


def rollout(model, temperature, ambient, loads, duties, dt, previous_duty, tuning):
    """Return objective, peak state and its objective gradient with respect to duties."""
    cost = 0.0
    peak = float("-inf")
    states = []
    gradient = []
    for index, (load, duty) in enumerate(zip(loads, duties, strict=True)):
        conductance = model.natural_w_k + model.forced_w_k * duty
        time_scale = dt / model.capacitance_j_k
        decay = exp(-conductance * time_scale)
        equilibrium = ambient + load / conductance
        delta = temperature - equilibrium
        temperature = equilibrium + decay * delta
        duty_derivative = model.forced_w_k * (
            -(1 - decay) * load / conductance ** 2 - time_scale * decay * delta
        )
        peak = max(peak, temperature)
        excess = max(0.0, temperature - tuning.tracking_target_c)
        weight = 1.0 + tuning.terminal_weight * (index == len(duties) - 1)
        move = duty - previous_duty
        cost += tuning.energy_weight * fan_power_w(duty) + weight * excess ** 2
        cost += tuning.move_weight * move ** 2
        states.append((decay, duty_derivative, 2 * weight * excess))
        gradient.append(tuning.energy_weight * 28.5 * duty ** 2 + 2 * tuning.move_weight * move)
        if index:
            gradient[index - 1] -= 2 * tuning.move_weight * move
        previous_duty = duty

    adjoint = 0.0
    for index in reversed(range(len(states))):
        decay, duty_derivative, state_gradient = states[index]
        adjoint += state_gradient
        gradient[index] += adjoint * duty_derivative
        adjoint *= decay
    return cost, peak, gradient


def plan(model, temperature, ambient, loads, *, dt, previous_duty, warm_start,
         minimum_duty, limit_c, tuning, max_move=1.0):
    """Search feasible command sequences using projected gradient and backtracking."""
    def evaluate(duties):
        return rollout(model, temperature, ambient, loads, duties, dt, previous_duty, tuning)

    def project(values):
        prior = previous_duty
        bounded = []
        for value in values:
            prior = min(1.0, prior + max_move, max(minimum_duty, prior - max_move, value))
            bounded.append(prior)
        return tuple(bounded)

    initial = warm_start or (previous_duty,) * len(loads)
    duties = None
    cost = float("inf")
    for seed in (initial, (1.0,) * len(loads), (minimum_duty,) * len(loads)):
        seed = project(seed)
        seed_cost, peak, seed_gradient = evaluate(seed)
        if peak < limit_c and seed_cost < cost:
            duties, cost, gradient = seed, seed_cost, seed_gradient
    if duties is None:
        return None

    step = 0.15
    for _ in range(10):
        for _ in range(7):
            candidate = project(
                duty - step * derivative
                for duty, derivative in zip(duties, gradient, strict=True)
            )
            descent = sum(g * (new - old) for g, new, old in zip(gradient, candidate, duties))
            if -descent < 1e-7:
                return duties
            new_cost, new_peak, new_gradient = evaluate(candidate)
            if new_peak < limit_c and new_cost <= cost + 0.001 * descent:
                duties, cost, gradient = candidate, new_cost, new_gradient
                step = min(0.30, step * 1.4)
                break
            step *= 0.5
        else:
            break
    return duties
