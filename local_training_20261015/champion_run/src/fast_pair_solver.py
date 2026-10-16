"""Prospective solver only: exact split-variable elastic-net pair objective.

This independent module does not alter any registered SAGA experiment. A caller
must freeze a new solver identity, source hashes and options before real use.
There is no CLI and importing this module never reads data or fits a model.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


SOLVER_ID = 'pair_logistic_split_nonnegative_lbfgsb_v1'
DEFAULT_OPTIONS = {
    'maxiter': 4000, 'maxfun': 12000, 'ftol': 1e-13, 'gtol': 1e-9,
    'maxls': 50, 'maxcor': 20,
}


def validate_problem(dif, q, effective_C, l1_ratio):
    dif = np.asarray(dif, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if dif.ndim != 2 or min(dif.shape) < 1 or q.shape != (len(dif),):
        raise ValueError('Expected a nonempty P by d matrix and P weights')
    if not np.isfinite(dif).all() or not np.isfinite(q).all() or not (q > 0).all():
        raise ValueError('Differences and strictly positive weights must be finite')
    if not np.isclose(q.sum(), len(q), rtol=0, atol=1e-10):
        raise ValueError('Weights must have mean one; do not silently renormalize')
    if not np.isfinite(effective_C) or effective_C <= 0 or not 0 <= l1_ratio <= 1:
        raise ValueError('Invalid elastic-net penalty')
    n_mirrored = 2 * len(q)
    l1 = l1_ratio / (effective_C * n_mirrored)
    l2 = (1 - l1_ratio) / (effective_C * n_mirrored)
    return dif, q, l1, l2


def smooth_value_gradient(w, dif, q, lambda2):
    """Mean weighted unmirrored pair loss and L2; analytic stable gradient."""
    margins = dif @ w
    value = np.dot(q, np.logaddexp(0., -margins)) / len(q)
    value += .5 * lambda2 * np.dot(w, w)
    gradient = -(dif.T @ (q * expit(-margins))) / len(q) + lambda2 * w
    return float(value), gradient


def split_value_gradient(uv, dif, q, lambda1, lambda2):
    """F(u,v)=smooth(u-v)+lambda1*sum(u+v), with u,v >= 0."""
    d = dif.shape[1]
    w = uv[:d] - uv[d:]
    value, gradient = smooth_value_gradient(w, dif, q, lambda2)
    return value + lambda1 * float(uv.sum()), np.r_[gradient + lambda1,
                                                 -gradient + lambda1]


def objective_and_kkt(dif, w, q, effective_C, l1_ratio):
    """Same original-coefficient KKT definition as weighted_model_core."""
    dif, q, l1, l2 = validate_problem(dif, q, effective_C, l1_ratio)
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (dif.shape[1],) or not np.isfinite(w).all():
        raise ValueError('Invalid coefficient vector')
    smooth, gradient = smooth_value_gradient(w, dif, q, l2)
    residual = np.where(w != 0, np.abs(gradient + l1 * np.sign(w)),
                        np.maximum(np.abs(gradient) - l1, 0))
    # Strong-convexity bound applies only to the mathematical original objective.
    gap_bound = float(np.dot(residual, residual) / (2 * l2)) if l2 > 0 else None
    return {
        'objective_value': float(smooth + l1 * np.abs(w).sum()),
        'kkt_max': float(residual.max()),
        'lambda1_mean_loss': l1, 'lambda2_mean_loss': l2,
        'active_coefficients': int(np.count_nonzero(w)),
        'objective_gap_upper_bound_from_subgradient': gap_bound,
    }


@dataclass
class PairLinearEstimator:
    """Minimal serializable decision-score interface; scores are not probabilities."""
    coef_: np.ndarray
    n_iter_: np.ndarray

    def decision_function(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.coef_.shape[1] or not np.isfinite(x).all():
            raise ValueError('Invalid transformed prediction matrix')
        return x @ self.coef_.ravel()


def solve_pair_differences(dif, q, effective_C, l1_ratio=.25, options=None):
    """Optimize fixed differences. No preprocessing, dates, labels or test access.

    This is a numerical solver change, not a new ranking loss. Starts at zero,
    has lower bounds zero and no upper bounds, and performs no coefficient
    thresholding. The caller controls threadpool limits and accounts one fit.
    Returns even failed/unfinished optimizer results for complete trial logging.
    """
    dif, q, l1, l2 = validate_problem(dif, q, effective_C, l1_ratio)
    settings = dict(DEFAULT_OPTIONS)
    if options is not None:
        if set(options) - set(settings):
            raise ValueError('Unregistered solver option')
        settings.update(options)
    if min(settings[k] for k in ('maxiter', 'maxfun', 'maxls', 'maxcor')) <= 0:
        raise ValueError('Iteration/function/memory limits must be positive')
    if settings['ftol'] < 0 or settings['gtol'] <= 0:
        raise ValueError('Invalid stopping tolerance')
    d = dif.shape[1]
    started = time.perf_counter()
    result = minimize(split_value_gradient, np.zeros(2 * d),
                      args=(dif, q, l1, l2), method='L-BFGS-B', jac=True,
                      bounds=[(0., None)] * (2 * d), options=settings)
    seconds = time.perf_counter() - started
    uv = np.asarray(result.x, dtype=np.float64)
    if not np.isfinite(uv).all() or (uv < 0).any():
        raise ArithmeticError('Optimizer returned nonfinite/infeasible coefficients')
    w = uv[:d] - uv[d:]
    diagnostic = objective_and_kkt(dif, w, q, effective_C, l1_ratio)
    split_value, split_gradient = split_value_gradient(uv, dif, q, l1, l2)
    projected = np.where(uv == 0, np.minimum(split_gradient, 0), split_gradient)
    details = dict(diagnostic, solver=SOLVER_ID, solver_options=settings,
                   optimizer_success=bool(result.success), optimizer_status=int(result.status),
                   optimizer_message=str(result.message), n_iter=int(result.nit),
                   function_evaluations=int(result.nfev), gradient_evaluations=int(result.njev),
                   elapsed_seconds=float(seconds), effective_C=float(effective_C),
                   derived_pair_rows=2 * len(q), final_dimensions=d,
                   initial_coefficients='zero', bounds='u>=0,v>=0,no_upper_bounds',
                   split_objective_value=float(split_value),
                   split_projected_gradient_max=float(np.abs(projected).max()),
                   overlapping_positive_negative_mass=float(np.minimum(uv[:d], uv[d:]).sum()),
                   numerically_eligible=bool(result.success and diagnostic['kkt_max'] <= 1e-4),
                   kkt_objective='mean_weighted_pair_logistic_plus_elastic_net')
    estimator = PairLinearEstimator(w.reshape(1, -1), np.asarray([result.nit], dtype=int))
    return estimator, details
