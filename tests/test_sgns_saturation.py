"""Independent checks of the target, Fourier reduction, and SGNS gradients."""

import sys
from pathlib import Path

import pytest

for dependency in ("numpy", "scipy", "threadpoolctl"):
    pytest.importorskip(dependency)

import numpy as np  # noqa: E402
from scipy.linalg import circulant  # noqa: E402
from scipy.optimize._numdiff import approx_derivative  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sgns_saturation as experiment  # noqa: E402


def test_sgns_gradient_and_exact_optimum():
    p = np.array([[0.2, 0.8], [0.8, 0.2]])
    pi = np.array([0.5, 0.5])
    positive = pi[:, None] * p
    negative = 5 * pi[:, None] * pi
    x = np.array([0.3, -0.2, 0.4, 0.7, -0.1, 0.6, 0.2, -0.5])
    _, gradient = experiment.loss_gradient(x, positive, negative, 2)
    numerical = approx_derivative(
        lambda y: experiment.loss_gradient(y, positive, negative, 2)[0], x
    ).ravel()
    np.testing.assert_allclose(gradient, numerical, atol=1e-10)
    m, _, u, v = experiment.exact_factors(p, pi)
    np.testing.assert_allclose(u @ v.T, m, atol=1e-14)
    np.testing.assert_allclose(u.T @ u, v.T @ v, atol=1e-14)
    loss, grad = experiment.loss_gradient(
        np.stack([u, v]).ravel(), positive, negative, 2
    )
    assert loss == pytest.approx(experiment.free_loss(positive, negative))
    assert np.max(abs(grad)) < 1e-14


def test_geometric_kernel_matches_direct_series():
    a = np.array([[0, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=float)
    p, pi, degree = experiment.context_kernel(a)
    transition = a / degree[:, None]
    power = np.eye(4)
    direct = np.zeros((4, 4))
    for lag in range(1, 80):
        power = power @ transition
        direct += 0.5**lag * power
    np.testing.assert_allclose(p, direct, atol=1e-14)
    np.testing.assert_allclose(pi @ p, pi, atol=1e-14)
    assert p.min() > 0


def test_circulant_norm_matches_dense_balanced_factors():
    n, d = 16, 6
    a = experiment.circulant_row(n, d, np.arange(1, n // 2))
    p = 0.5 * a / d + 0.5 / n
    row = np.log(n * p / 5)
    exact = experiment.spectral_circulant_norm(row)
    eig, vec = np.linalg.eigh(circulant(row))
    u = vec * np.sqrt(abs(eig))
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), exact["raw_norm"])
    np.testing.assert_allclose(
        np.linalg.norm(u - u.mean(0), axis=1), exact["centered_norm"]
    )
    delta = np.log1p(n / d)
    np.testing.assert_allclose(np.var(row), experiment.occupancy_shape(d / n))
    np.testing.assert_allclose(circulant(row), np.log(0.5 / 5) + delta * circulant(a))


def test_local_fourier_components_match_dense_factorization():
    s, n, d, tau = 8, 24, 4, 0.01
    a = experiment.circulant_row(s, d, np.arange(1, s // 2))
    adjacency = np.kron(np.eye(n // s), circulant(a))
    block = np.kron(np.eye(n // s), np.ones((s, s)))
    p = (1 - tau) * (0.5 * adjacency / d + 0.5 * block / s) + tau / n
    _, _, u, _ = experiment.exact_factors(p, np.ones(n) / n)
    outside = np.log(tau / 5)
    eigen = np.fft.fft(np.log(n * p[0, :s] / 5) - outside).real
    residual2 = np.sum(abs(eigen[1:])) / s
    community2 = (n // s - 1) * abs(eigen[0]) / n
    common2 = abs(eigen[0] + n * outside) / n
    assert np.linalg.norm(u[0]) ** 2 == pytest.approx(common2 + community2 + residual2)
    assert np.linalg.norm(u[0] - u[:s].mean(0)) ** 2 == pytest.approx(residual2)


def test_hub_intervention_preserves_background_and_saturates_local_neighbors():
    background, order, group, attempts = experiment.background_graph(128, 32, 0)
    assert attempts >= 1
    assert len(set(order)) == 127
    previous = background
    for d in (1, 10, 31, 64, 127):
        graph = experiment.add_hub(background, order, d)
        np.testing.assert_array_equal(graph[1:, 1:], background[1:, 1:])
        assert np.all(graph >= previous)
        assert graph[0].sum() == d
        assert graph[0, group == 0].sum() <= 31
        assert np.diag(graph).sum() == 0
        previous = graph
    assert graph[0, group == 0].sum() == 31


def test_balance_preserves_scores_and_centered_metrics():
    rng = np.random.default_rng(3)
    u, v = rng.normal(size=(2, 8, 3))
    ub, vb = experiment.balanced_factors(u, v)
    np.testing.assert_allclose(ub @ vb.T, u @ v.T, atol=1e-14)
    np.testing.assert_allclose(ub.T @ ub, vb.T @ vb, atol=1e-14)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    groups = np.arange(8) // 4
    first = experiment.factor_metrics(ub, groups)
    second = experiment.factor_metrics(ub @ q, groups)
    for key in first:
        assert first[key] == pytest.approx(second[key])


def test_peak_rule_retains_negative_and_weak_results():
    def rows(values):
        return [{"degree": i + 1, "r": r} for i, r in enumerate(values)]

    assert not experiment.peak(rows([3, 2, 1]), "r")["qualifies"]
    assert not experiment.peak(rows([1, 1.01, 1]), "r")["qualifies"]
    assert experiment.peak(rows([1, 2, 1]), "r")["qualifies"]


def test_repeated_edge_weight_changes_degree_but_not_sgns_target():
    background, order, _, _ = experiment.background_graph(128, 32, 1)
    adjacency = experiment.add_hub(background, order, 10)
    first, pi1, degree1 = experiment.context_kernel(adjacency)
    repeated, pi2, degree2 = experiment.context_kernel(7 * adjacency)
    np.testing.assert_allclose(degree2, 7 * degree1)
    np.testing.assert_allclose(first, repeated, atol=1e-14)
    np.testing.assert_allclose(pi1, pi2, atol=1e-14)
    np.testing.assert_allclose(np.log(first / pi1), np.log(repeated / pi2), atol=1e-12)


def test_saved_targets_and_factors_match_the_declared_objective():
    root = experiment.DEFAULT_OUTPUT
    if not (root / "fit/n256_s64_seed0.json.gz").exists():
        pytest.skip("Requires completed saturation experiment artifacts")
    exact_rows = {}
    for path in (root / "hub").glob("*.json.gz"):
        for row in experiment.read_json(path)["records"]:
            if row["kernel"] == "geometric":
                key = tuple(row[k] for k in ("n", "s", "seed", "degree"))
                exact_rows[key] = row
    fit_count = 0
    for path in (root / "fit").glob("*.json.gz"):
        for row in experiment.read_json(path)["records"]:
            fit_count += 1
            key = tuple(row[k] for k in ("n", "s", "seed", "degree"))
            assert row["target_sha256"] == exact_rows[key]["target_sha256"]
            assert row["adjacency_sha256"] == exact_rows[key]["adjacency_sha256"]
            assert row["loss_gap"] >= -1e-12
    assert fit_count == 564
    rows = experiment.read_json(root / "fit/n256_s64_seed0.json.gz")["records"]
    background, order, groups, _ = experiment.background_graph(256, 64, 0)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        for row in rows:
            file = root / "factors" / f"d{row['degree']}_{row['start']}.npz"
            saved = np.load(file)
            u, v = saved["u"], saved["v"]
            assert experiment.digest(np.stack([u, v])) == row["factor_sha256"]
            graph = experiment.add_hub(background, order, row["degree"])
            p, pi, _ = experiment.context_kernel(graph)
            score = u @ v.T
            # Direct logistic expression, separate from the optimizer's objective.
            direct = np.sum(
                pi[:, None] * p * np.log1p(np.exp(-score))
                + 5 * pi[:, None] * pi * np.log1p(np.exp(score))
            )
            assert direct == pytest.approx(row["loss"], abs=1e-12)
            assert np.linalg.norm(u[0]) == pytest.approx(row["raw_norm"], abs=1e-12)
            np.testing.assert_allclose(u.T @ u, v.T @ v, atol=1e-10)
