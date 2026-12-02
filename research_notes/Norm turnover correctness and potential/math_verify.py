# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.4.1", "sympy==1.14.0"]
# ///
"""Audit manuscript algebra using symbolic identities and labeled synthetic examples.

Inputs: --manuscript identifies the audited main.tex solely for SHA-256 provenance.
Outputs: deterministic JSON to --output, or stdout when omitted. All numerical
examples are synthetic verification/counterexamples, never empirical study data.
Run from the repository root:
    python3 'research_notes/Norm turnover correctness and potential/math_verify.py' \
        --manuscript paper/current/main.tex \
        --output 'research_notes/Norm turnover correctness and potential/math_verification.json'
Fresh environment: uv run --script <this file> --manuscript <path> --output <path>.
PEP 723 pins dependencies; Python and library versions are recorded in the output.
The seed and tolerance are CLI parameters. Assertions test stated identities;
finite numerical checks do not substitute for the proofs in mathematics.md.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class Config:
    seed: int
    tolerance: float


def array(matrix: sp.Matrix) -> np.ndarray:
    return np.array(matrix.evalf(), dtype=float)


def assert_zero(value: sp.Expr | sp.Matrix) -> None:
    if isinstance(value, sp.MatrixBase):
        assert all(sp.simplify(entry) == 0 for entry in value)
    else:
        assert sp.simplify(value) == 0


def balanced(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, singular, right_t = np.linalg.svd(matrix, full_matrices=False)
    keep = singular > 1e-12
    return left[:, keep] * np.sqrt(singular[keep]), right_t[keep].T * np.sqrt(singular[keep])


def kl(conditional: np.ndarray, marginal: np.ndarray) -> np.ndarray:
    ratio = np.divide(conditional, marginal[None, :])
    logs = np.zeros_like(ratio)
    np.log(ratio, out=logs, where=conditional > 0)
    return np.sum(conditional * logs, axis=1)


def run(config: Config) -> dict[str, Any]:
    rng = np.random.default_rng(config.seed)
    tol = config.tolerance
    result: dict[str, Any] = {"all_examples": "synthetic mathematical verification, not empirical data"}

    positive, negative = sp.symbols("a b", positive=True)
    x = sp.symbols("x", real=True)
    objective = -positive * sp.log(1 + sp.exp(-x)) - negative * sp.log(1 + sp.exp(x))
    first = (positive - negative * sp.exp(x)) / (1 + sp.exp(x))
    second = -(positive + negative) * sp.exp(x) / (1 + sp.exp(x)) ** 2
    assert_zero(sp.diff(objective, x) - first)
    assert_zero(sp.diff(objective, x, 2) - second)
    assert_zero(first.subs(x, sp.log(positive / negative)))
    result["sgns_scalar"] = {"first_derivative": str(first), "second_derivative": str(second), "optimum": "log(a/b), for a,b>0"}

    theta = sp.Matrix([sp.Rational(1, 5), sp.Rational(2, 5), sp.Rational(3, 5), sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(3, 4)])
    membership = sp.Matrix([[1, 0]] * 3 + [[0, 1]] * 3)
    block = sp.Matrix([[sp.Rational(1, 2), sp.Rational(1, 5)], [sp.Rational(1, 5), sp.Rational(2, 5)]])
    theta_diag = sp.diag(*theta)
    masses = membership.T * theta
    kappa = block * masses
    omega = theta_diag * membership * block * membership.T * theta_diag
    degree = omega * sp.ones(6, 1)
    volume = sum(degree)
    assert all(0 < entry <= 1 for entry in omega)
    assert_zero(degree - theta_diag * membership * kappa)
    assert_zero(volume - (masses.T * block * masses)[0])
    q_basis = sp.diag(*[sp.sqrt(v) for v in theta]) * membership * sp.diag(*[1 / sp.sqrt(v) for v in masses])
    degree_inv_sqrt = sp.diag(*[1 / sp.sqrt(v) for v in degree])
    scale = sp.diag(*[sp.sqrt(masses[i] / kappa[i]) for i in range(2)])
    h = scale * block * scale
    normalized = degree_inv_sqrt * omega * degree_inv_sqrt
    assert_zero(q_basis.T * q_basis - sp.eye(2))
    assert_zero(normalized - q_basis * h * q_basis.T)
    projection = q_basis * q_basis.T
    assert all(sp.simplify(projection[i, i] - theta[i] / masses[i // 3]) == 0 for i in range(6))
    diagonal_error = degree_inv_sqrt * sp.diag(*omega.diagonal()) * degree_inv_sqrt
    assert all(sp.simplify(diagonal_error[i, i] - theta[i] * block[i // 3, i // 3] / kappa[i // 3]) == 0 for i in range(6))
    for i in range(6):
        for j in range(6):
            assert_zero(normalized[i, j] / sp.sqrt(normalized[i, i] * normalized[j, j]) - block[i // 3, j // 3] / sp.sqrt(block[i // 3, i // 3] * block[j // 3, j // 3]))
    result["dc_sbm_exact_identities"] = ["degree", "volume", "Q orthonormal", "S=QHQ^T", "projector diagonal theta/s", "diagonal-removal bound", "PSD eigenvalue-weighted cosine"]

    transition = sp.diag(*[1 / v for v in degree]) * omega
    block_transition = sp.diag(*[1 / v for v in kappa]) * block * sp.diag(*masses)
    endpoint = sp.diag(*[1 / v for v in masses]) * membership.T * theta_diag
    for lag in range(1, 6):
        assert_zero(transition ** lag - membership * block_transition ** lag * endpoint)
    weights = [sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 6)]
    f = sum((weights[r - 1] * block_transition ** r for r in range(1, 4)), sp.zeros(2))
    window = sum((weights[r - 1] * transition ** r for r in range(1, 4)), sp.zeros(6))
    stationary = degree / volume
    joint = sp.diag(*stationary) * window
    g = sp.diag(*kappa) * f * sp.diag(*[1 / v for v in masses]) / volume
    assert_zero(joint - theta_diag * membership * g * membership.T * theta_diag)
    assert_zero(joint - joint.T)
    assert_zero(joint * sp.ones(6, 1) - stationary)
    left, _ = balanced(array(joint))
    multipliers = array(theta).ravel()
    raw_ray_error = max(np.max(np.abs(left[:3] / multipliers[:3, None] - left[0] / multipliers[0])), np.max(np.abs(left[3:] / multipliers[3:, None] - left[3] / multipliers[3])))
    assert raw_ray_error < tol
    result["walk_identities"] = {"exact_lags_checked": [1, 2, 3, 4, 5], "exact_window_weights": [str(w) for w in weights], "J_factorization_and_symmetry": True, "raw_ray_numerical_error": float(raw_ray_error)}

    alpha = sp.symbols("alpha", real=True)
    ti, tj, ka, kb, sb, fab, za, kval, vol, gab = sp.symbols("ti tj ka kb sb fab za k vol gab", positive=True)
    score_ratio = (ti * ka / vol) * (tj * fab / sb) / (kval * (ti * ka / vol) * (tj * kb) ** alpha / za)
    expected = fab * za * tj ** (1 - alpha) / (sb * kb ** alpha * kval)
    assert_zero(score_ratio - expected)
    sym_ratio = 2 * ti * tj * gab / (kval * ((ti * ka / vol) * (tj * kb) ** alpha / za + (tj * kb / vol) * (ti * ka) ** alpha / za))
    sym_expected = 2 * gab * vol * za / (kval * (tj ** (alpha - 1) * ka * kb ** alpha + ti ** (alpha - 1) * kb * ka ** alpha))
    assert_zero(sym_ratio - sym_expected)
    degree_np = array(degree).ravel()
    stationary_np = array(stationary).ravel()
    scores = []
    for exponent in [0.0, 0.75, 1.0, 1.4]:
        noise = degree_np ** exponent
        noise /= noise.sum()
        score = np.log(array(window) / (5 * noise[None, :]))
        left, right = balanced(score)
        center_row_error = max(np.max(np.abs(left[:3] - left[0])), np.max(np.abs(left[3:] - left[3])))
        assert center_row_error < tol
        assert np.linalg.matrix_rank(score, tol) <= 2
        if exponent == 1:
            assert np.max(np.abs(right[:3] - right[0])) < tol
            assert np.max(np.abs(right[3:] - right[3])) < tol
        difference = score[0, 1] - score[0, 0]
        assert abs(difference - (1 - exponent) * np.log(multipliers[1] / multipliers[0])) < tol
        scores.append({"alpha": exponent, "rank": int(np.linalg.matrix_rank(score, tol)), "balanced_center_within_block_error": float(center_row_error)})
    result["ordered_and_symmetric_scores"] = {"corrected_symmetric_ratio": str(sym_expected), "ordered_all_alpha": scores}

    missing_plus_ratios = []
    for propensity_i in [1.0, 2.0]:
        substitutions = {alpha: sp.Rational(3, 4), ti: propensity_i, tj: 1, ka: 1, kb: 1}
        summands = [tj ** (alpha - 1) * ka * kb ** alpha, ti ** (alpha - 1) * kb * ka ** alpha]
        correct = float(sum(summands).subs(substitutions))
        wrong = float(sp.prod(summands).subs(substitutions))
        missing_plus_ratios.append(correct / wrong)
    assert abs(missing_plus_ratios[0] - missing_plus_ratios[1]) > tol
    result["missing_plus_counterexample"] = {"ratio_of_correct_denominator_to_printed_product": missing_plus_ratios, "cannot_absorb_error_into_block_constant": True}

    zero_row_left = np.array([[1.0], [0.0]])
    assert np.linalg.matrix_rank(zero_row_left @ zero_row_left.T) == 1
    zero_support = np.array([[0.0, 1.0], [1.0, 0.0]])
    averaged = (zero_support + zero_support @ zero_support) / 2
    assert np.linalg.matrix_rank(zero_support) == 2 and np.linalg.matrix_rank(averaged) == 1
    result["support_and_ray_counterexamples"] = {"minimal_factor_with_zero_row": zero_row_left.tolist(), "one_lag_F": zero_support.tolist(), "one_lag_score": "diagonal -infinity; off diagonal log(2/k)", "two_lag_equal_window_F": averaged.tolist(), "full_rank_B_does_not_prevent_window_rank_collapse": True}

    independent_score = -np.log(5) * np.ones((3, 3))
    independent_left, _ = balanced(independent_score)
    assert np.max(np.abs(np.linalg.norm(independent_left, axis=1) - np.sqrt(np.log(5)))) < tol
    result["zero_KL_nonzero_balanced_norm"] = {"K_i": 0, "k": 5, "exact_balanced_norm": float(np.sqrt(np.log(5))), "reason": "constant score intercept -log k"}
    result["tied_psd_counterexample"] = {"model": "K=1, q=pi, k=5", "unconstrained_symmetric_score_eigenvalues": np.linalg.eigvalsh(independent_score).tolist(), "negative_diagonal_prevents_UUt": True, "tied_global_optimum": "U=0, proved by Jensen and mean dot product >=0"}

    original_left, original_right = balanced(array(joint))
    transform = np.array([[2.0, 0.7], [0.0, 0.4]])
    changed_left = original_left @ transform
    changed_right = original_right @ np.linalg.inv(transform).T
    assert np.max(np.abs(changed_left @ changed_right.T - array(joint))) < tol
    restored_left, restored_right = balanced(changed_left @ changed_right.T)
    assert np.max(np.abs(restored_left.T @ restored_left - restored_right.T @ restored_right)) < tol
    assert np.max(np.abs(restored_left @ restored_left.T - original_left @ original_left.T)) < tol
    balanced_gram = restored_left @ restored_left.T
    assert np.max(np.abs(balanced_gram @ balanced_gram - array(joint) @ array(joint).T)) < tol
    result["gauge_checks"] = {"score_invariant_under_GL": True, "raw_norm_changes": bool(np.max(np.abs(np.linalg.norm(changed_left, axis=1) - np.linalg.norm(original_left, axis=1))) > tol), "balanced_gram_square_equals_MMt": True}

    for _ in range(1000):
        row = rng.normal(size=5)
        rho = np.linalg.norm(row)
        perturbation = rng.normal(size=5)
        perturbation *= rng.uniform(0.01, 0.99) * rho / np.linalg.norm(perturbation)
        estimate = row + perturbation
        epsilon = np.linalg.norm(perturbation)
        assert abs(np.linalg.norm(estimate) - rho) <= epsilon + tol
        assert np.linalg.norm(estimate / np.linalg.norm(estimate) - row / rho) <= 2 * epsilon / rho + tol
    result["stability_numerical_examples"] = 1000
    d_general = np.diag([1.0, 2.0, 5.0])
    gamma, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    phi = np.diag([1.0, -0.4, 0.2])
    root_d = np.diag(np.sqrt(np.diag(d_general)))
    inverse_root = np.linalg.inv(root_d)
    rhat = inverse_root @ gamma @ phi @ gamma.T @ inverse_root
    generalized_u = root_d @ gamma
    assert np.max(np.abs(d_general @ rhat @ generalized_u - generalized_u @ phi)) < tol
    result["generalized_eigenproblem"] = {"D_Rhat_U_equals_U_Phi": True, "Gamma_is_not_ordinary_Rhat_eigenbasis_residual": float(np.max(np.abs(rhat @ gamma - gamma @ phi)))}

    path = np.zeros((4, 4))
    for i in range(3):
        path[i, i + 1] = path[i + 1, i] = 1
    degrees = path.sum(axis=1)
    pi = degrees / degrees.sum()
    p = path / degrees[:, None]
    direct_kl = kl(p, pi)
    formula_kl = np.log(degrees.sum() / degrees) - (path @ np.log(degrees)) / degrees
    assert np.max(np.abs(direct_kl - formula_kl)) < tol
    smooth = 0.9 * p + 0.1 * pi[None, :]
    full_score = np.log(smooth / (5 * pi[None, :]))
    exact_left, _ = balanced(full_score)
    result["population_vs_realization_counterexample"] = {"model": "K=1, theta_i=1, B=1/2, n=4; Bernoulli loopless realization is path4", "probability_of_this_labeled_realization": "1/64", "proxy_KL": [0] * 4, "realized_degrees": degrees.tolist(), "realized_KL": direct_kl.tolist(), "unsmoothed_optimum": "log(6/(k*d_i*d_j)) on edges, -infinity otherwise", "auxiliary_smoothed_model": "0.9*T + 0.1*1*pi^T (explicit teleportation regularization, not original experiment)", "exact_optimal_balanced_norms_smoothed": np.linalg.norm(exact_left, axis=1).tolist()}

    regular_edges = [(0, 1), (0, 6), (0, 7), (1, 2), (1, 7), (2, 3),
                     (2, 8), (3, 4), (3, 9), (4, 5), (4, 9), (5, 6),
                     (5, 10), (6, 10), (7, 11), (8, 9), (8, 11), (10, 11)]
    regular_adjacency = np.zeros((12, 12))
    for source, destination in regular_edges:
        regular_adjacency[source, destination] = 1
        regular_adjacency[destination, source] = 1
    assert np.array_equal(regular_adjacency.sum(axis=1), np.full(12, 3))
    reachable = {0}
    for _ in range(12):
        reachable.update(int(j) for i in list(reachable)
                         for j in np.flatnonzero(regular_adjacency[i]))
    assert len(reachable) == 12
    regular_q = np.full(12, 1 / 12)
    regular_t = 0.9 * regular_adjacency / 3 + 0.1 * regular_q[None, :]
    regular_kl = kl(regular_t, regular_q)
    exact_kl = sp.Rational(37, 40) * sp.log(sp.Rational(37, 10)) + sp.Rational(3, 40) * sp.log(sp.Rational(1, 10))
    assert np.max(np.abs(regular_kl - float(exact_kl))) < tol
    regular_score = np.log(regular_t / (5 * regular_q[None, :]))
    regular_left, regular_right = balanced(regular_score)
    regular_norm = np.linalg.norm(regular_left, axis=1)
    regular_eigenvalue, regular_eigenvector = np.linalg.eigh(regular_score)
    alternative_norm = np.sqrt((regular_eigenvector ** 2) @ np.abs(regular_eigenvalue))
    score_residual = float(np.max(np.abs(regular_score - regular_left @ regular_right.T)))
    eigen_residual = float(np.max(np.abs(regular_score @ regular_eigenvector - regular_eigenvector * regular_eigenvalue)))
    assert score_residual < tol and eigen_residual < tol
    assert np.max(np.abs(regular_norm - alternative_norm)) < tol
    assert np.ptp(regular_norm) > 0.09
    result["same_exposure_same_KL_different_balanced_norm"] = {
        "construction": "audit-created connected cubic graph; fixed edge list from NetworkX 3.6.1 frucht_graph, no runtime NetworkX dependency",
        "edges": regular_edges,
        "degree": 3,
        "center_and_negative_distribution": "uniform 1/12",
        "transition": "0.9*A/3 + 0.1*J/12; explicit audit teleportation",
        "every_row_KL_exact": str(exact_kl),
        "every_row_KL_decimal": float(exact_kl),
        "score_exact": "log(1/50)*J + log(37)*A",
        "balanced_norms": regular_norm.tolist(),
        "norm_spread": float(np.ptp(regular_norm)),
        "score_reconstruction_max_abs_residual": score_residual,
        "eigenproblem_max_abs_residual": eigen_residual,
        "svd_eigen_norm_max_disagreement": float(np.max(np.abs(regular_norm - alternative_norm))),
        "verification_tolerance": tol,
        "scope": "constructive numerical counterexample for exact score geometry, not interval-certified proof and not the manuscript experiment",
    }

    c_equal = np.ones(4) / 4
    marginals = [c_equal @ p, pi @ p]
    mixture_checks = []
    for center_share, marginal in zip([c_equal, pi], marginals):
        original_kl = kl(p, marginal)
        for mixing in [0.0, 1 / 3, 2 / 3, 1.0]:
            mixed = (1 - mixing) * p + mixing * marginal[None, :]
            assert np.max(np.abs(center_share @ mixed - marginal)) < tol
            assert np.all(kl(mixed, marginal) <= (1 - mixing) * original_kl + tol)
        mixture_checks.append({"center_share": center_share.tolist(), "noise": marginal.tolist(), "KL": original_kl.tolist()})
    result["mixing_and_exposure_controls"] = {"fixed_c_mixing_preserves_q_and_contracts_KL": True, "changing_c_changes_q_and_KL": mixture_checks}

    u = sp.symbols("u", positive=True)
    cutoff = ((3 + sp.sqrt(5)) / 2)
    assert_zero((sp.sqrt(u) + 1 - u).subs(u, cutoff))
    elasticity = sp.sqrt(u) / (2 * (sp.sqrt(u) + 1))
    assert_zero(sp.diff(sp.log(sp.sqrt(u) + 1), u) * u - elasticity)
    assert sp.limit(elasticity, u, sp.oo) == sp.Rational(1, 2)
    assert_zero(sp.diff(elasticity, u) - 1 / (4 * sp.sqrt(u) * (sp.sqrt(u) + 1) ** 2))
    slope_at_cutoff = float(elasticity.subs(u, cutoff) - sp.Rational(2, 5))
    slope_at_100 = float(elasticity.subs(u, 100) - sp.Rational(2, 5))
    assert slope_at_cutoff < 0 < slope_at_100
    result["retention_and_response_counterexample"] = {"correct_retention": "min(1, sqrt(t/p)+t/p)", "active_cutoff_p_over_t": str(cutoff), "cutoff_decimal": float(cutoff), "active_exposure_elasticity": str(elasticity), "elasticity_just_after_cutoff": float(elasticity.subs(u, cutoff)), "elasticity_increases_toward_half": True, "synthetic_response": "F(log m,K)=log m+0.4 K; K=C-log d; p proportional d", "degree_slopes": {"before_cutoff": 0.6, "just_after_cutoff": slope_at_cutoff, "p_over_t_100": slope_at_100}, "turning_points": "local maximum at p/t=(3+sqrt5)/2, local minimum at p/t=16; not a single inverted-U"}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.tolerance <= 0:
        parser.error("--tolerance must be positive")
    config = Config(seed=args.seed, tolerance=args.tolerance)
    result = {
        "input": {"manuscript": str(args.manuscript), "sha256": hashlib.sha256(args.manuscript.read_bytes()).hexdigest()},
        "dependencies": {"python": platform.python_version(), "numpy": np.__version__, "sympy": sp.__version__},
        "config": {"seed": config.seed, "tolerance": config.tolerance},
        "checks": run(config),
        "status": "all assertions passed",
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
