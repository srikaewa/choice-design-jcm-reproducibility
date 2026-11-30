from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, qmc


VOT_SE_CAP = 10.0


@dataclass(frozen=True)
class ObjectiveVector:
    bayes_d: float
    tail_d: float
    difficulty: float
    level_imbalance: float
    correlation: float
    vot_se: float

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.bayes_d,
                self.tail_d,
                self.difficulty,
                self.level_imbalance,
                self.correlation,
                self.vot_se,
            ],
            dtype=float,
        )


@dataclass
class RepairInfo:
    clipped: int = 0
    duplicates: int = 0
    plausibility: int = 0
    dominance: int = 0
    attempts: int = 0
    success: bool = False

    def as_dict(self) -> dict[str, int | bool]:
        return {
            "repair_clipped": self.clipped,
            "repair_duplicates": self.duplicates,
            "repair_plausibility": self.plausibility,
            "repair_dominance": self.dominance,
            "repair_attempts": self.attempts,
            "repair_success": self.success,
        }


class ChoiceDesignProblem:
    """Discrete alternative-specific stated-choice design problem.

    A design is an integer array with shape (T, J, K), where entries index
    alternative-specific discrete levels. The estimable parameter vector is
    [generic attribute slopes, J-1 alternative-specific constants].
    """

    objective_names = ("bayes_d", "tail_d", "difficulty", "level_imbalance", "correlation", "vot_se")

    def __init__(self, cfg: dict, prior_cfg: dict, difficulty_cfg: dict | None = None):
        self.cfg = cfg
        self.name = str(cfg.get("name", "problem"))
        self.T = int(cfg["tasks"])
        self.alternatives = list(cfg["alternatives"])
        self.attributes = list(cfg["attributes"])
        self.J = len(self.alternatives)
        self.K = len(self.attributes)
        self.P = self.K + self.J - 1
        self.scales = np.asarray(cfg["scales"], dtype=float)
        self.tau = np.asarray(cfg["dominance_tolerance"], dtype=float)
        self.bus_fast_limit = float(cfg.get("bus_faster_than_car_limit", 15.0))
        self.rail_rel_limit = float(cfg.get("rail_reliability_worse_than_bus_limit", 8.0))
        vot_cfg = cfg.get("vot", {})
        self.vot_time_attr = str(vot_cfg.get("time", "Time"))
        self.vot_cost_attr = str(vot_cfg.get("cost", "Cost"))
        self.alt_index = {name: i for i, name in enumerate(self.alternatives)}
        self.attr_index = {name: i for i, name in enumerate(self.attributes)}

        self.levels: list[list[np.ndarray]] = []
        for alt in self.alternatives:
            self.levels.append([
                np.asarray(cfg["levels"][alt][attr], dtype=float)
                for attr in self.attributes
            ])
        self.n_levels = np.array(
            [[len(self.levels[j][k]) for k in range(self.K)] for j in range(self.J)],
            dtype=int,
        )

        raw_slopes = np.asarray(prior_cfg["true_raw_slopes"], dtype=float)
        true_asc = np.asarray(prior_cfg["true_asc"], dtype=float)
        if len(raw_slopes) != self.K or len(true_asc) != self.J - 1:
            raise ValueError("Prior dimensions do not match the problem")
        self.theta_true = np.concatenate([raw_slopes * self.scales, true_asc])
        self.prior_mean_scale = float(prior_cfg["mean_scale"])
        self.theta_prior_mean = self.theta_true * self.prior_mean_scale
        self.prior_sd = np.asarray(prior_cfg["sd_scaled"], dtype=float)
        if len(self.prior_sd) != self.P:
            raise ValueError("prior sd dimension does not match model parameter dimension")
        self.train_draw_count = int(prior_cfg.get("train_draws", prior_cfg.get("draws", 64)))
        self.test_draw_count = int(prior_cfg.get("test_draws", 1024))
        self.cvar_alpha = float(prior_cfg.get("cvar_alpha", 0.90))

        dc = difficulty_cfg or {}
        self.entropy_lower = float(dc.get("entropy_lower", 0.65))
        self.entropy_upper = float(dc.get("entropy_upper", 0.95))
        self.pmax_lower = float(dc.get("pmax_lower", 0.40))
        self.pmax_upper = float(dc.get("pmax_upper", 0.85))
        self.gap_upper = float(dc.get("probability_gap_upper", 0.45))

    def clone_with_difficulty(self, values: list[float] | tuple[float, ...]) -> "ChoiceDesignProblem":
        dc = {
            "entropy_lower": values[0],
            "entropy_upper": values[1],
            "pmax_lower": values[2],
            "pmax_upper": values[3],
            "probability_gap_upper": values[4],
        }
        # Reconstruct prior config from current values.
        prior = {
            "true_raw_slopes": (self.theta_true[: self.K] / self.scales).tolist(),
            "true_asc": self.theta_true[self.K :].tolist(),
            "mean_scale": self.prior_mean_scale,
            "sd_scaled": self.prior_sd.tolist(),
            "train_draws": self.train_draw_count,
            "test_draws": self.test_draw_count,
            "cvar_alpha": self.cvar_alpha,
        }
        return ChoiceDesignProblem(self.cfg, prior, dc)

    def vot_abs_log_error(self, est: np.ndarray, truth: np.ndarray) -> float:
        """|log(VOT_hat / VOT_true)| from scaled parameter vectors; sign-robust, capped at log(1e3)."""
        it = self.attr_index[self.vot_time_attr]
        ic = self.attr_index[self.vot_cost_attr]
        if abs(est[ic]) < 1e-12 or abs(est[it]) < 1e-12:
            return float(np.log(1e3))
        return float(min(abs(np.log(abs(est[it] / est[ic]) / abs(truth[it] / truth[ic]))), np.log(1e3)))

    def vot_signed_abs_log_error(self, est: np.ndarray, truth: np.ndarray) -> float:
        """Sign-aware error: penalize reversals; retain legacy absolute-ratio metric separately."""
        if self.vot_sign_reversed(est, truth):
            return float(np.log(1e3))
        return self.vot_abs_log_error(est, truth)

    def vot_sign_reversed(self, est: np.ndarray, truth: np.ndarray) -> bool:
        """Flag any reversed sign of the time or cost slope, including simultaneous reversals."""
        it = self.attr_index[self.vot_time_attr]
        ic = self.attr_index[self.vot_cost_attr]
        return bool(np.sign(est[it]) != np.sign(truth[it]) or np.sign(est[ic]) != np.sign(truth[ic]))

    def vot_in_cost_per_hour(self, theta_scaled: np.ndarray) -> float:
        """Physical currency units/hour when the time attribute is measured in minutes."""
        it = self.attr_index[self.vot_time_attr]
        ic = self.attr_index[self.vot_cost_attr]
        raw = np.asarray(theta_scaled[:self.K], dtype=float) / self.scales
        return float(60.0 * raw[it] / raw[ic])

    def raw_slopes(self, theta_scaled: np.ndarray) -> np.ndarray:
        return np.asarray(theta_scaled[: self.K], dtype=float) / self.scales

    def sample_prior_draws(
        self,
        seed: int,
        mean_scale: float | None = None,
        n: int | None = None,
        distribution: str = "normal",
    ) -> np.ndarray:
        n = self.train_draw_count if n is None else int(n)
        scale = self.prior_mean_scale if mean_scale is None else float(mean_scale)
        mean = self.theta_true * scale
        d = len(mean)
        sampler = qmc.Sobol(d=d, scramble=True, seed=seed)
        m = int(np.ceil(np.log2(max(2, n))))
        u = sampler.random_base2(m=m)[:n]
        z = norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
        if distribution == "normal":
            draws = mean + z * self.prior_sd
        elif distribution == "diffuse":
            draws = mean + z * (1.75 * self.prior_sd)
        elif distribution == "shifted":
            shifted = mean.copy()
            shifted[: self.K] *= 0.70
            draws = shifted + z * self.prior_sd
        elif distribution == "mixture":
            draws = mean + z * self.prior_sd
            mask = u[:, 0] > 0.5
            draws[mask, : self.K] *= 0.65
            draws[mask, self.K :] += 0.20
        elif distribution == "correlated":
            corr = np.eye(d)
            corr[: self.K, : self.K] = 0.35
            np.fill_diagonal(corr, 1.0)
            L = np.linalg.cholesky(corr)
            draws = mean + (z @ L.T) * self.prior_sd
        else:
            raise ValueError(f"Unknown prior distribution: {distribution}")
        draws[:, : self.K] = -np.abs(draws[:, : self.K])
        return draws

    def decode(self, design: np.ndarray) -> np.ndarray:
        design = np.asarray(design, dtype=int)
        x = np.empty((self.T, self.J, self.K), dtype=float)
        for j in range(self.J):
            for k in range(self.K):
                x[:, j, k] = self.levels[j][k][design[:, j, k]]
        return x

    def model_matrix(self, design: np.ndarray) -> np.ndarray:
        x = self.decode(design)
        X = np.zeros((self.T, self.J, self.P), dtype=float)
        X[:, :, : self.K] = x / self.scales
        for j in range(1, self.J):
            X[:, j, self.K + j - 1] = 1.0
        return X

    def utilities(self, design: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return np.einsum("tjp,p->tj", self.model_matrix(design), theta)

    def probabilities(self, design: np.ndarray, theta: np.ndarray) -> np.ndarray:
        v = self.utilities(design, theta)
        return np.exp(v - logsumexp(v, axis=1, keepdims=True))

    def fisher_information(self, design: np.ndarray, theta: np.ndarray) -> np.ndarray:
        X = self.model_matrix(design)
        p = self.probabilities(design, theta)
        info = np.zeros((self.P, self.P), dtype=float)
        for t in range(self.T):
            W = np.diag(p[t]) - np.outer(p[t], p[t])
            info += X[t].T @ W @ X[t]
        return info

    def d_error(self, design: np.ndarray, theta: np.ndarray, ridge: float = 1e-9) -> float:
        return float(self.d_errors(design, np.asarray(theta, dtype=float)[None, :], ridge=ridge)[0])

    def information_matrices(self, design: np.ndarray, thetas: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
        """Vectorized Fisher information matrices for one design and many parameters."""
        X = self.model_matrix(design)
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        v = np.einsum("tjp,dp->dtj", X, thetas)
        v -= np.max(v, axis=2, keepdims=True)
        p = np.exp(v)
        p /= np.sum(p, axis=2, keepdims=True)
        first = np.einsum("dtj,tjp,tjq->dpq", p, X, X, optimize=True)
        mean_x = np.einsum("dtj,tjp->dtp", p, X, optimize=True)
        second = np.einsum("dtp,dtq->dpq", mean_x, mean_x, optimize=True)
        return first - second + ridge * np.eye(self.P)[None, :, :]

    def ew_d_error(self, design: np.ndarray, thetas: np.ndarray, ridge: float = 1e-9) -> float:
        """Expected-weighted D-error using the determinant of mean information."""
        info = np.mean(self.information_matrices(design, thetas, ridge=ridge), axis=0)
        sign, logdet = np.linalg.slogdet(info)
        if sign <= 0 or not np.isfinite(logdet):
            return 1e6
        return float(np.exp(-logdet / self.P))

    def d_errors(self, design: np.ndarray, thetas: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
        info = self.information_matrices(design, thetas, ridge=ridge)
        sign, logdet = np.linalg.slogdet(info)
        out = np.exp(-logdet / self.P)
        out[(sign <= 0) | (~np.isfinite(logdet))] = 1e6
        return out.astype(float)

    def vot_relative_ses(self, design: np.ndarray, thetas: np.ndarray, ridge: float = 1e-9) -> np.ndarray:
        """Delta-method relative standard error of VOT = theta_time / theta_cost.

        Equals sqrt(h' I^-1 h) with h = [1/theta_time, -1/theta_cost] on the two
        slope coordinates, one value per prior draw, clipped to VOT_SE_CAP.
        Singular, non-finite or near-zero-coefficient cases return VOT_SE_CAP.
        """
        thetas = np.atleast_2d(np.asarray(thetas, dtype=float))
        it = self.attr_index[self.vot_time_attr]
        ic = self.attr_index[self.vot_cost_attr]
        info = self.information_matrices(design, thetas, ridge=ridge)
        out = np.full(len(thetas), VOT_SE_CAP, dtype=float)
        for d in range(len(thetas)):
            tt, tc = thetas[d, it], thetas[d, ic]
            if abs(tt) < 1e-6 or abs(tc) < 1e-6:
                continue
            h = np.zeros(self.P)
            h[it], h[ic] = 1.0 / tt, -1.0 / tc
            try:
                var = float(h @ np.linalg.solve(info[d], h))
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(var) and var >= 0:
                out[d] = min(np.sqrt(var), VOT_SE_CAP)
        return out

    @staticmethod
    def geometric_mean(values: np.ndarray) -> float:
        return float(np.exp(np.mean(np.log(np.clip(values, 1e-14, None)))))

    def tail_geometric_mean(self, values: np.ndarray, alpha: float | None = None) -> float:
        alpha = self.cvar_alpha if alpha is None else float(alpha)
        values = np.asarray(values, dtype=float)
        n_tail = max(1, int(np.ceil((1.0 - alpha) * len(values))))
        worst = np.sort(values)[-n_tail:]
        return self.geometric_mean(worst)

    def hard_violation_counts(self, design: np.ndarray) -> tuple[int, int, int]:
        x = self.decode(design)
        dom = 0
        plaus = 0
        duplicates = self.T - len({tuple(row.ravel()) for row in np.asarray(design, dtype=int)})
        for t in range(self.T):
            task = x[t]
            for j in range(self.J):
                others = [m for m in range(self.J) if m != j]
                if all(np.all(task[j] + self.tau <= task[m]) for m in others):
                    dom += 1
                    break
            if {"Car", "Bus"}.issubset(self.alt_index) and "Time" in self.attr_index:
                car = self.alt_index["Car"]
                bus = self.alt_index["Bus"]
                time_k = self.attr_index["Time"]
                if task[bus, time_k] < task[car, time_k] - self.bus_fast_limit:
                    plaus += 1
            if {"Bus", "Rail"}.issubset(self.alt_index) and "Reliability" in self.attr_index:
                bus = self.alt_index["Bus"]
                rail = self.alt_index["Rail"]
                rel_k = self.attr_index["Reliability"]
                if task[rail, rel_k] > task[bus, rel_k] + self.rail_rel_limit:
                    plaus += 1
        return dom, plaus, duplicates

    def is_feasible(self, design: np.ndarray) -> bool:
        return self.hard_violation_counts(design) == (0, 0, 0)

    def random_design(self, rng: np.random.Generator, feasible: bool = True, max_tries: int = 5000) -> np.ndarray:
        for _ in range(max_tries):
            d = np.empty((self.T, self.J, self.K), dtype=int)
            for j in range(self.J):
                for k in range(self.K):
                    d[:, j, k] = rng.integers(0, self.n_levels[j, k], size=self.T)
            if not feasible or self.is_feasible(d):
                return d
        raise RuntimeError("Unable to generate a feasible design within max_tries")

    def _nearest_allowed_index(self, j: int, k: int, condition) -> int | None:
        valid = [idx for idx, value in enumerate(self.levels[j][k]) if condition(value)]
        return None if not valid else int(valid[0])

    def repair_targeted(
        self,
        design: np.ndarray,
        rng: np.random.Generator,
        attempts: int = 30,
    ) -> tuple[np.ndarray, RepairInfo]:
        d = np.asarray(design, dtype=int).copy()
        info = RepairInfo()
        # Stage 1: bounds and discrete level indices.
        for j in range(self.J):
            for k in range(self.K):
                before = d[:, j, k].copy()
                d[:, j, k] = np.clip(d[:, j, k], 0, self.n_levels[j, k] - 1)
                info.clipped += int(np.sum(before != d[:, j, k]))

        for attempt in range(1, attempts + 1):
            info.attempts = attempt
            dom, plaus, dup = self.hard_violation_counts(d)
            if (dom, plaus, dup) == (0, 0, 0):
                info.success = True
                return d, info

            # Stage 2: duplicates. Change the most over-used cell to an under-used level.
            seen: dict[tuple[int, ...], int] = {}
            duplicate_rows: list[int] = []
            for t, row in enumerate(d):
                key = tuple(row.ravel())
                if key in seen:
                    duplicate_rows.append(t)
                else:
                    seen[key] = t
            for t in duplicate_rows:
                candidates: list[tuple[int, int, int, int]] = []
                for j in range(self.J):
                    for k in range(self.K):
                        counts = np.bincount(d[:, j, k], minlength=self.n_levels[j, k])
                        old = int(d[t, j, k])
                        under = np.flatnonzero(counts == counts.min())
                        for level in under:
                            if int(level) != old:
                                candidates.append((int(counts[old] - counts[level]), j, k, int(level)))
                if candidates:
                    best_gap = max(c[0] for c in candidates)
                    ties = [c for c in candidates if c[0] == best_gap]
                    _, j, k, level = ties[int(rng.integers(0, len(ties)))]
                    d[t, j, k] = level
                    info.duplicates += 1

            # Stage 3: transport plausibility with the smallest feasible level movement.
            x = self.decode(d)
            if {"Car", "Bus"}.issubset(self.alt_index) and "Time" in self.attr_index:
                car, bus = self.alt_index["Car"], self.alt_index["Bus"]
                k = self.attr_index["Time"]
                for t in range(self.T):
                    threshold = x[t, car, k] - self.bus_fast_limit
                    if x[t, bus, k] < threshold:
                        valid = [idx for idx, value in enumerate(self.levels[bus][k]) if value >= threshold]
                        if valid:
                            old = int(d[t, bus, k])
                            new = min(valid, key=lambda idx: abs(idx - old))
                            d[t, bus, k] = int(new)
                            info.plausibility += 1
            x = self.decode(d)
            if {"Bus", "Rail"}.issubset(self.alt_index) and "Reliability" in self.attr_index:
                bus, rail = self.alt_index["Bus"], self.alt_index["Rail"]
                k = self.attr_index["Reliability"]
                for t in range(self.T):
                    threshold = x[t, bus, k] + self.rail_rel_limit
                    if x[t, rail, k] > threshold:
                        valid = [idx for idx, value in enumerate(self.levels[rail][k]) if value <= threshold]
                        if valid:
                            old = int(d[t, rail, k])
                            new = min(valid, key=lambda idx: abs(idx - old))
                            d[t, rail, k] = int(new)
                            info.plausibility += 1

            # Stage 4: break strong dominance with the smallest one-level deterioration
            # of the dominant alternative, or one-level improvement of a competitor.
            x = self.decode(d)
            for t in range(self.T):
                task = x[t]
                dominant = None
                for j in range(self.J):
                    others = [m for m in range(self.J) if m != j]
                    if all(np.all(task[j] + self.tau <= task[m]) for m in others):
                        dominant = j
                        break
                if dominant is None:
                    continue
                moves: list[tuple[float, int, int, int]] = []
                j = dominant
                for k in range(self.K):
                    old = int(d[t, j, k])
                    if old + 1 < self.n_levels[j, k]:
                        span = max(self.levels[j][k][-1] - self.levels[j][k][0], 1e-9)
                        delta = (self.levels[j][k][old + 1] - self.levels[j][k][old]) / span
                        moves.append((float(delta), j, k, old + 1))
                for m in range(self.J):
                    if m == j:
                        continue
                    for k in range(self.K):
                        old = int(d[t, m, k])
                        if old > 0:
                            span = max(self.levels[m][k][-1] - self.levels[m][k][0], 1e-9)
                            delta = (self.levels[m][k][old] - self.levels[m][k][old - 1]) / span
                            moves.append((float(delta), m, k, old - 1))
                if moves:
                    min_delta = min(m[0] for m in moves)
                    ties = [m for m in moves if abs(m[0] - min_delta) < 1e-12]
                    _, jj, kk, new = ties[int(rng.integers(0, len(ties)))]
                    d[t, jj, kk] = int(new)
                    info.dominance += 1

        info.success = self.is_feasible(d)
        return d, info

    def repair(
        self,
        design: np.ndarray,
        rng: np.random.Generator,
        attempts: int = 30,
        mode: str = "targeted",
        return_info: bool = False,
    ) -> np.ndarray | None | tuple[np.ndarray | None, RepairInfo]:
        if mode == "reject":
            ok = self.is_feasible(design)
            result = np.asarray(design, dtype=int).copy() if ok else None
            info = RepairInfo(attempts=1, success=ok)
        elif mode == "targeted":
            result, info = self.repair_targeted(design, rng, attempts=attempts)
            if not info.success:
                result = None
        else:
            raise ValueError("repair mode must be 'targeted' or 'reject'")
        return (result, info) if return_info else result

    def difficulty_penalty(self, design: np.ndarray, theta: np.ndarray) -> float:
        p = self.probabilities(design, theta)
        entropy = -np.sum(p * np.log(np.clip(p, 1e-14, 1.0)), axis=1) / np.log(self.J)
        pmax = np.max(p, axis=1)
        sorted_p = np.sort(p, axis=1)
        gap = sorted_p[:, -1] - sorted_p[:, -2]
        entropy_loss = np.maximum(0.0, self.entropy_lower - entropy) ** 2 + np.maximum(0.0, entropy - self.entropy_upper) ** 2
        pmax_loss = np.maximum(0.0, self.pmax_lower - pmax) ** 2 + np.maximum(0.0, pmax - self.pmax_upper) ** 2
        gap_loss = np.maximum(0.0, gap - self.gap_upper) ** 2
        return float(np.mean(entropy_loss + pmax_loss + gap_loss))

    def level_imbalance(self, design: np.ndarray) -> float:
        d = np.asarray(design, dtype=int)
        total = 0.0
        cells = 0
        for j in range(self.J):
            for k in range(self.K):
                L = self.n_levels[j, k]
                counts = np.bincount(d[:, j, k], minlength=L) / self.T
                total += np.sum(np.abs(counts - 1.0 / L)) / 2.0
                cells += 1
        return float(total / max(cells, 1))

    def correlation_penalty(self, design: np.ndarray) -> float:
        return self.correlation_diagnostics(design)["mean_abs_correlation"]

    def correlation_diagnostics(self, design: np.ndarray) -> dict[str, float]:
        x = self.decode(design).reshape(self.T, self.J * self.K)
        std = np.std(x, axis=0)
        valid = std > 1e-12
        constant_columns = int(np.sum(~valid))
        if np.sum(valid) < 2:
            return {
                "mean_abs_correlation": 1.0,
                "max_abs_correlation": 1.0,
                "correlation_condition_number": float("inf"),
                "correlation_min_eigenvalue": 0.0,
                "correlation_constant_columns": float(constant_columns),
            }
        c = np.corrcoef(x[:, valid], rowvar=False)
        off = np.abs(c[np.triu_indices_from(c, k=1)])
        eigenvalues = np.linalg.eigvalsh(c)
        min_eigenvalue = float(np.min(eigenvalues))
        condition_number = float(np.inf) if min_eigenvalue <= 1e-12 else float(np.max(eigenvalues) / min_eigenvalue)
        return {
            "mean_abs_correlation": float(np.mean(off)) if off.size else 0.0,
            "max_abs_correlation": float(np.max(off)) if off.size else 0.0,
            "correlation_condition_number": condition_number,
            "correlation_min_eigenvalue": min_eigenvalue,
            "correlation_constant_columns": float(constant_columns),
        }

    def objectives(self, design: np.ndarray, prior_draws: np.ndarray, prior_mean: np.ndarray) -> ObjectiveVector:
        ds = self.d_errors(design, prior_draws)
        return ObjectiveVector(
            bayes_d=self.geometric_mean(ds),
            tail_d=self.tail_geometric_mean(ds),
            difficulty=self.difficulty_penalty(design, prior_mean),
            level_imbalance=self.level_imbalance(design),
            correlation=self.correlation_penalty(design),
            vot_se=self.geometric_mean(self.vot_relative_ses(design, prior_draws)),
        )

    def external_metrics(self, design: np.ndarray, test_draws: np.ndarray, prior_mean: np.ndarray) -> dict[str, float]:
        ds = self.d_errors(design, test_draws)
        q90 = float(np.quantile(ds, self.cvar_alpha))
        correlation = self.correlation_diagnostics(design)
        return {
            "test_bayes_d": self.geometric_mean(ds),
            "test_tail_d": self.tail_geometric_mean(ds),
            "test_vot_se": self.geometric_mean(self.vot_relative_ses(design, test_draws)),
            "test_q90_d": q90,
            "difficulty": self.difficulty_penalty(design, prior_mean),
            "level_imbalance": self.level_imbalance(design),
            "correlation": correlation["mean_abs_correlation"],
            "max_abs_correlation": correlation["max_abs_correlation"],
            "correlation_condition_number": correlation["correlation_condition_number"],
            "correlation_min_eigenvalue": correlation["correlation_min_eigenvalue"],
            "correlation_constant_columns": correlation["correlation_constant_columns"],
        }

    def mutate_random(self, design: np.ndarray, rng: np.random.Generator, n_changes: int = 2) -> np.ndarray:
        d = np.asarray(design, dtype=int).copy()
        for _ in range(n_changes):
            t = int(rng.integers(0, self.T))
            j = int(rng.integers(0, self.J))
            k = int(rng.integers(0, self.K))
            old = int(d[t, j, k])
            choices = [v for v in range(self.n_levels[j, k]) if v != old]
            if not choices:  # single-level cell (e.g. a constant attribute)
                continue
            d[t, j, k] = int(rng.choice(choices))
        return d

    def design_rows(self, design: np.ndarray) -> list[dict[str, Any]]:
        x = self.decode(design)
        rows: list[dict[str, Any]] = []
        for t in range(self.T):
            for j, alt in enumerate(self.alternatives):
                row: dict[str, Any] = {"task": t + 1, "alternative": alt}
                for k, attr in enumerate(self.attributes):
                    row[attr.lower().replace(" ", "_")] = x[t, j, k]
                rows.append(row)
        return rows
