"""Exact best-bound solver for the I-CSI 0-1 knapsack subproblem."""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BnBResult:
    selected: np.ndarray
    objective: float
    total_weight: float
    upper_bound: float
    relative_gap: float
    status: str
    nodes_explored: int
    nodes_pruned: int
    elapsed_s: float

    @property
    def is_optimal(self) -> bool:
        return self.status == "optimal"


def _fractional_upper_bound(
    weights: np.ndarray,
    values: np.ndarray,
    level: int,
    used_weight: float,
    value: float,
    capacity: float,
) -> float:
    remaining = capacity - used_weight
    if remaining < -1.0e-12:
        return float("-inf")
    bound = float(value)
    for index in range(level, len(weights)):
        weight = float(weights[index])
        item_value = float(values[index])
        if weight <= remaining + 1.0e-15:
            remaining -= weight
            bound += item_value
        else:
            if remaining > 0:
                bound += item_value * remaining / weight
            break
    return bound


def _prefer_solution(
    value: float,
    weight: float,
    selected_ids: tuple[int, ...],
    best_value: float,
    best_weight: float,
    best_ids: tuple[int, ...],
    tolerance: float,
) -> bool:
    if value > best_value + tolerance:
        return True
    if abs(value - best_value) <= tolerance:
        if weight < best_weight - tolerance:
            return True
        if abs(weight - best_weight) <= tolerance and selected_ids < best_ids:
            return True
    return False


def solve_knapsack_bnb(
    weights,
    values,
    *,
    capacity: float = 1.0,
    client_ids: Optional[np.ndarray] = None,
    relative_gap: float = 0.0,
    max_nodes: int = 100000,
    timeout_s: float = 300.0,
    tolerance: float = 1.0e-12,
) -> BnBResult:
    """Solve a positive-value 0-1 knapsack using a fractional LP bound."""

    weights = np.asarray(weights, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if weights.ndim != 1 or values.shape != weights.shape:
        raise ValueError("weights and values must be matching vectors.")
    if not np.isfinite(weights).all() or not np.isfinite(values).all():
        raise ValueError("weights and values must be finite.")
    if np.any(weights <= 0) or np.any(values <= 0):
        raise ValueError("BnB items require positive weights and values.")
    if capacity <= 0 or relative_gap < 0 or max_nodes <= 0 or timeout_s <= 0:
        raise ValueError("Invalid BnB capacity, gap, node limit, or timeout.")
    if client_ids is None:
        client_ids = np.arange(len(weights), dtype=np.int64)
    else:
        client_ids = np.asarray(client_ids, dtype=np.int64)
        if client_ids.shape != weights.shape or len(np.unique(client_ids)) != len(client_ids):
            raise ValueError("client_ids must be a unique vector matching the items.")

    if not len(weights):
        return BnBResult(
            selected=np.zeros(0, dtype=bool),
            objective=0.0,
            total_weight=0.0,
            upper_bound=0.0,
            relative_gap=0.0,
            status="optimal",
            nodes_explored=0,
            nodes_pruned=0,
            elapsed_s=0.0,
        )

    density = values / weights
    order = np.lexsort((client_ids, -values, -density))
    sorted_weights = weights[order]
    sorted_values = values[order]
    sorted_ids = client_ids[order]

    greedy_positions = []
    greedy_weight = 0.0
    greedy_value = 0.0
    for position, (weight, value) in enumerate(zip(sorted_weights, sorted_values)):
        if greedy_weight + weight <= capacity + tolerance:
            greedy_positions.append(position)
            greedy_weight += float(weight)
            greedy_value += float(value)
    best_value = greedy_value
    best_weight = greedy_weight
    best_positions = tuple(greedy_positions)
    best_ids = tuple(sorted(int(sorted_ids[index]) for index in best_positions))

    root_bound = _fractional_upper_bound(
        sorted_weights, sorted_values, 0, 0.0, 0.0, capacity
    )
    sequence = itertools.count()
    heap = [(-root_bound, next(sequence), 0, 0.0, 0.0, tuple())]
    nodes_explored = 0
    nodes_pruned = 0
    status = "optimal"
    start = time.perf_counter()

    while heap:
        elapsed = time.perf_counter() - start
        if elapsed >= timeout_s:
            status = "timeout"
            break
        if nodes_explored >= max_nodes:
            status = "node_limit"
            break
        global_upper = -heap[0][0]
        if best_value > tolerance and relative_gap > 0:
            gap = max(0.0, global_upper - best_value) / abs(best_value)
            if gap <= relative_gap:
                status = "gap_satisfied"
                break

        negative_bound, _, level, used_weight, value, positions = heapq.heappop(heap)
        bound = -negative_bound
        nodes_explored += 1
        if bound <= best_value + tolerance:
            nodes_pruned += 1
            continue

        selected_ids = tuple(sorted(int(sorted_ids[index]) for index in positions))
        if _prefer_solution(
            value,
            used_weight,
            selected_ids,
            best_value,
            best_weight,
            best_ids,
            tolerance,
        ):
            best_value = float(value)
            best_weight = float(used_weight)
            best_positions = positions
            best_ids = selected_ids
        if level >= len(sorted_weights):
            continue

        next_level = level + 1
        include_weight = used_weight + float(sorted_weights[level])
        if include_weight <= capacity + tolerance:
            include_value = value + float(sorted_values[level])
            include_positions = positions + (level,)
            include_ids = tuple(
                sorted(int(sorted_ids[index]) for index in include_positions)
            )
            if _prefer_solution(
                include_value,
                include_weight,
                include_ids,
                best_value,
                best_weight,
                best_ids,
                tolerance,
            ):
                best_value = include_value
                best_weight = include_weight
                best_positions = include_positions
                best_ids = include_ids
            include_bound = _fractional_upper_bound(
                sorted_weights,
                sorted_values,
                next_level,
                include_weight,
                include_value,
                capacity,
            )
            if include_bound > best_value + tolerance:
                heapq.heappush(
                    heap,
                    (
                        -include_bound,
                        next(sequence),
                        next_level,
                        include_weight,
                        include_value,
                        include_positions,
                    ),
                )
            else:
                nodes_pruned += 1

        exclude_bound = _fractional_upper_bound(
            sorted_weights,
            sorted_values,
            next_level,
            used_weight,
            value,
            capacity,
        )
        if exclude_bound > best_value + tolerance:
            heapq.heappush(
                heap,
                (
                    -exclude_bound,
                    next(sequence),
                    next_level,
                    used_weight,
                    value,
                    positions,
                ),
            )
        else:
            nodes_pruned += 1

    elapsed = time.perf_counter() - start
    upper_bound = max(best_value, -heap[0][0] if heap else best_value)
    final_gap = (
        max(0.0, upper_bound - best_value) / abs(best_value)
        if best_value > tolerance
        else (0.0 if upper_bound <= tolerance else float("inf"))
    )
    selected = np.zeros(len(weights), dtype=bool)
    if best_positions:
        selected[order[np.asarray(best_positions, dtype=np.int64)]] = True
    return BnBResult(
        selected=selected,
        objective=float(best_value),
        total_weight=float(best_weight),
        upper_bound=float(upper_bound),
        relative_gap=float(final_gap),
        status=status,
        nodes_explored=nodes_explored,
        nodes_pruned=nodes_pruned,
        elapsed_s=float(elapsed),
    )


def solve_knapsack_brute_force(
    weights,
    values,
    *,
    capacity: float = 1.0,
    tolerance: float = 1.0e-12,
) -> tuple[np.ndarray, float]:
    weights = np.asarray(weights, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if weights.ndim != 1 or values.shape != weights.shape:
        raise ValueError("weights and values must be matching vectors.")
    if len(weights) > 24:
        raise ValueError("Brute-force oracle is restricted to at most 24 items.")
    best_mask = np.zeros(len(weights), dtype=bool)
    best_value = 0.0
    best_weight = 0.0
    best_ids: tuple[int, ...] = tuple()
    for bits in range(1 << len(weights)):
        mask = np.asarray(
            [(bits >> index) & 1 for index in range(len(weights))], dtype=bool
        )
        weight = float(weights[mask].sum())
        if weight > capacity + tolerance:
            continue
        value = float(values[mask].sum())
        ids = tuple(np.flatnonzero(mask).tolist())
        if _prefer_solution(
            value,
            weight,
            ids,
            best_value,
            best_weight,
            best_ids,
            tolerance,
        ):
            best_mask = mask
            best_value = value
            best_weight = weight
            best_ids = ids
    return best_mask, best_value
