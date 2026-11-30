from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .problem import ChoiceDesignProblem


def common_uniforms(problem: ChoiceDesignProblem, respondents: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((problem.T, respondents))


def simulate_counts_from_uniforms(
    problem: ChoiceDesignProblem,
    design: np.ndarray,
    theta_true: np.ndarray,
    uniforms: np.ndarray,
) -> np.ndarray:
    p = problem.probabilities(design, theta_true)
    cumulative = np.cumsum(p, axis=1)
    counts = np.zeros((problem.T, problem.J), dtype=int)
    for t in range(problem.T):
        choices = np.sum(uniforms[t, :, None] > cumulative[t][None, :], axis=1)
        counts[t] = np.bincount(choices, minlength=problem.J)
    return counts


def simulate_counts(
    problem: ChoiceDesignProblem,
    design: np.ndarray,
    theta_true: np.ndarray,
    respondents: int,
    seed: int,
) -> np.ndarray:
    return simulate_counts_from_uniforms(
        problem, design, theta_true, common_uniforms(problem, respondents, seed)
    )


def loglik_grad_hess(
    problem: ChoiceDesignProblem,
    design: np.ndarray,
    counts: np.ndarray,
    theta: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Unpenalized multinomial-logit log likelihood, score, and Hessian."""
    X = problem.model_matrix(design)
    v = np.einsum("tjp,p->tj", X, theta)
    logp = v - logsumexp(v, axis=1, keepdims=True)
    p = np.exp(logp)
    n_t = counts.sum(axis=1)
    ll = float(np.sum(counts * logp))
    grad = np.zeros(problem.P)
    hess = np.zeros((problem.P, problem.P))
    for t in range(problem.T):
        grad += X[t].T @ (counts[t] - n_t[t] * p[t])
        W = np.diag(p[t]) - np.outer(p[t], p[t])
        hess -= n_t[t] * (X[t].T @ W @ X[t])
    return ll, grad, hess


def estimate_mnl(
    problem: ChoiceDesignProblem,
    design: np.ndarray,
    counts: np.ndarray,
    start: np.ndarray | None = None,
    max_iter: int = 100,
    initial_damping: float = 1e-8,
) -> tuple[np.ndarray, bool, int]:
    """Unpenalized MLE by damped Newton steps with Armijo backtracking.

    The diagonal term is numerical Hessian damping, not likelihood
    regularization. It is increased only when the Newton system is unstable.
    """
    theta = np.zeros(problem.P) if start is None else np.asarray(start, dtype=float).copy()
    ll, grad, hess = loglik_grad_hess(problem, design, counts, theta)
    converged = False
    damping = float(initial_damping)
    for it in range(1, max_iter + 1):
        solved = False
        for _ in range(8):
            try:
                step = np.linalg.solve(-hess + damping * np.eye(problem.P), grad)
                if np.all(np.isfinite(step)):
                    solved = True
                    break
            except np.linalg.LinAlgError:
                pass
            damping *= 10.0
        if not solved:
            step = np.linalg.pinv(-hess + damping * np.eye(problem.P)) @ grad

        alpha = 1.0
        accepted = False
        directional = float(np.dot(grad, step))
        for _ in range(30):
            candidate = theta + alpha * step
            ll_new, grad_new, hess_new = loglik_grad_hess(problem, design, counts, candidate)
            if np.isfinite(ll_new) and ll_new >= ll + 1e-4 * alpha * directional:
                theta, ll, grad, hess = candidate, ll_new, grad_new, hess_new
                accepted = True
                damping = max(initial_damping, damping / 2.0)
                break
            alpha *= 0.5
        if not accepted:
            damping *= 10.0
            if damping > 1e8:
                break
            continue
        if np.max(np.abs(alpha * step)) < 1e-8 or np.max(np.abs(grad)) < 1e-6:
            converged = True
            break
    return theta, converged, it
