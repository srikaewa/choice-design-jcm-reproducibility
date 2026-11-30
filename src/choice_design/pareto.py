from __future__ import annotations

import numpy as np


def set_objective_bounds(lower, upper) -> None:
    """Overwrite the shared reporting bounds in place (per scenario, from a pilot front)."""
    OBJECTIVE_LOWER[:] = np.asarray(lower, dtype=float)
    OBJECTIVE_UPPER[:] = np.asarray(upper, dtype=float)


def dominates(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> bool:
    return bool(np.all(a <= b + eps) and np.any(a < b - eps))


def nondominated_indices(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n = len(values)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i != j and dominates(values[j], values[i]):
                keep[i] = False
                break
    return np.flatnonzero(keep)


def fast_nondominated_sort(values: np.ndarray) -> list[list[int]]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    S = [[] for _ in range(n)]
    count = np.zeros(n, dtype=int)
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(values[p], values[q]):
                S[p].append(q)
            elif dominates(values[q], values[p]):
                count[p] += 1
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return fronts


def crowding_distance(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n, m = values.shape
    if n == 0:
        return np.array([], dtype=float)
    if n <= 2:
        return np.full(n, np.inf)
    dist = np.zeros(n, dtype=float)
    for k in range(m):
        order = np.argsort(values[:, k])
        dist[order[0]] = dist[order[-1]] = np.inf
        lo, hi = values[order[0], k], values[order[-1], k]
        if hi - lo <= 1e-15:
            continue
        for pos in range(1, n - 1):
            dist[order[pos]] += (
                values[order[pos + 1], k] - values[order[pos - 1], k]
            ) / (hi - lo)
    return dist


def environmental_selection(values: np.ndarray, max_size: int) -> np.ndarray:
    selected: list[int] = []
    for front in fast_nondominated_sort(values):
        if len(selected) + len(front) <= max_size:
            selected.extend(front)
        else:
            sub = values[front]
            cd = crowding_distance(sub)
            order = np.argsort(-cd)
            selected.extend([front[i] for i in order[: max_size - len(selected)]])
            break
    return np.asarray(selected, dtype=int)


def normalized_values(values: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if lo is None:
        lo = np.min(values, axis=0)
    if hi is None:
        hi = np.max(values, axis=0)
    return (values - lo) / np.maximum(hi - lo, 1e-12)


# Prespecified acceptable boxes for the small benchmark. Hypervolume is reported
# only after mapping every method with the same declared box and reference point.
OBJECTIVE_LOWER = np.array([0.10, 0.12, 0.0, 0.0, 0.0, 0.0], dtype=float)
OBJECTIVE_UPPER = np.array([0.38, 0.52, 0.12, 0.45, 0.65, 2.0], dtype=float)


def compromise_index(
    values: np.ndarray,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> int:
    """Choose a deterministic compromise with one common objective scale.

    Values outside the prespecified box are not clipped: they retain a distance
    penalty outside the box. Exact distance ties resolve to the first archive
    entry, making selection deterministic for a fixed archive ordering.
    """
    dimensions = np.asarray(values).shape[1]
    lo = (OBJECTIVE_LOWER if lower is None else np.asarray(lower, dtype=float))[:dimensions]
    hi = (OBJECTIVE_UPPER if upper is None else np.asarray(upper, dtype=float))[:dimensions]
    z = normalized_values(values, lo=lo, hi=hi)
    distance = np.sqrt(np.mean(z * z, axis=1))
    return int(np.flatnonzero(distance == np.min(distance))[0])


def map_to_unit_box(values: np.ndarray, lower: np.ndarray | None = None, upper: np.ndarray | None = None) -> np.ndarray:
    dimensions = np.asarray(values).shape[1]
    lo = (OBJECTIVE_LOWER if lower is None else np.asarray(lower, dtype=float))[:dimensions]
    hi = (OBJECTIVE_UPPER if upper is None else np.asarray(upper, dtype=float))[:dimensions]
    return np.clip((np.asarray(values, dtype=float) - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.10)


def hypervolume_mc(
    values: np.ndarray,
    reference: np.ndarray | None = None,
    samples: int = 12000,
    seed: int = 123,
    lower: np.ndarray | None = None,
    upper: np.ndarray | None = None,
) -> float:
    if len(values) == 0:
        return 0.0
    z = map_to_unit_box(values, lower=lower, upper=upper)
    ref = np.ones(z.shape[1]) * 1.10 if reference is None else np.asarray(reference, dtype=float)
    rng = np.random.default_rng(seed)
    pts = rng.random((samples, z.shape[1])) * ref
    dominated = np.zeros(samples, dtype=bool)
    for v in z:
        dominated |= np.all(v <= pts, axis=1)
    return float(np.mean(dominated) * np.prod(ref))


def igd_plus(approx: np.ndarray, reference_front: np.ndarray) -> float:
    """Inverted generational distance plus for minimization."""
    A = map_to_unit_box(np.asarray(approx, dtype=float))
    R = map_to_unit_box(np.asarray(reference_front, dtype=float))
    if len(A) == 0 or len(R) == 0:
        return float("nan")
    distances = []
    for r in R:
        # d+ penalizes only approximation coordinates worse than reference.
        diff = np.maximum(A - r, 0.0)
        distances.append(np.min(np.linalg.norm(diff, axis=1)))
    return float(np.mean(distances))


def additive_epsilon(approx: np.ndarray, reference_front: np.ndarray) -> float:
    A = map_to_unit_box(np.asarray(approx, dtype=float))
    R = map_to_unit_box(np.asarray(reference_front, dtype=float))
    if len(A) == 0 or len(R) == 0:
        return float("nan")
    eps_r = []
    for r in R:
        eps_r.append(np.min(np.max(A - r, axis=1)))
    return float(np.max(eps_r))


def archive_hv_contributions(values: np.ndarray, samples: int = 4000, seed: int = 123) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.array([], dtype=float)
    full = hypervolume_mc(values, samples=samples, seed=seed)
    out = np.zeros(len(values), dtype=float)
    for i in range(len(values)):
        reduced = np.delete(values, i, axis=0)
        out[i] = max(0.0, full - hypervolume_mc(reduced, samples=samples, seed=seed))
    return out
