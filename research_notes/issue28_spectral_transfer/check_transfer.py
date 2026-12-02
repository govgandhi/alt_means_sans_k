"""Verify algebra for the issue-28 spectral-transfer exploration.

Run from a clean checkout with Python 3.11+:
  python3 -m pip install numpy==2.4.1 sympy==1.14.0
  python3 research_notes/issue28_spectral_transfer/check_transfer.py

Inputs: explicit synthetic DCSBM parameters and two connected component graphs
defined below. Output: check_transfer.json beside this script. No empirical
training data are used. These checks verify algebra, parameter translation and
an exact counterexample, not the probabilistic theorem of Su--Wang--Zhang.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import sympy as sp


@dataclass(frozen=True)
class Config:
    tolerance: float = 1e-12
    propensities: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)
    block_probabilities: tuple[float, ...] = (0.1, 0.12)
    component_edges: tuple[tuple[int, int], ...] = (
        (0, 1), (1, 2), (1, 3), (2, 3), (3, 4)
    )


def normalized(matrix: np.ndarray) -> np.ndarray:
    degrees = matrix.sum(axis=1)
    assert np.all(degrees > 0)
    return matrix / np.sqrt(degrees[:, None] * degrees[None, :])


def run_checks(config: Config) -> dict[str, object]:
    zeta = sp.symbols("zeta", nonnegative=True)
    assert sp.expand((1 + zeta) ** 2 - 1) == 2 * zeta + zeta**2
    assert sp.cancel(
        (1 + zeta) ** 2 / (1 - zeta) ** 2 - 1
        - 4 * zeta / (1 - zeta) ** 2
    ) == 0
    theta, mass, block_size = sp.symbols("theta mass block_size", positive=True)
    assert sp.simplify(
        sp.sqrt((block_size * theta / mass) / block_size)
        - sp.sqrt(theta / mass)
    ) == 0

    component_size = len(config.propensities)
    blocks = len(config.block_probabilities)
    membership = np.repeat(np.arange(blocks), component_size)
    theta_array = np.tile(config.propensities, blocks)
    z = np.eye(blocks)[membership]
    b = np.diag(config.block_probabilities)
    masses = z.T @ theta_array
    sizes = z.sum(axis=0)
    kappa = b @ masses
    omega = theta_array[:, None] * (z @ b @ z.T) * theta_array[None, :]
    assert np.all((omega >= 0) & (omega <= 1))
    delta = omega.sum(axis=1)

    # Translate the manuscript's arbitrary block scaling to sum theta'_i = n_a.
    means = masses / sizes
    source_theta = theta_array / means[membership]
    source_b = means[:, None] * b * means[None, :]
    translated = source_theta[:, None] * (z @ source_b @ z.T) * source_theta[None, :]
    np.testing.assert_allclose(omega, translated, atol=config.tolerance)
    np.testing.assert_allclose(z.T @ source_theta, sizes, atol=config.tolerance)
    radius = np.sqrt(theta_array / masses[membership])
    np.testing.assert_allclose(radius, np.sqrt(source_theta / sizes[membership]))

    block_operator = b * np.sqrt(masses[:, None] * masses[None, :]) / np.sqrt(
        kappa[:, None] * kappa[None, :]
    )
    source_w = source_b @ (sizes / len(membership))
    source_b0 = source_b / np.sqrt(source_w[:, None] * source_w[None, :])
    np.testing.assert_allclose(
        source_b0,
        len(membership) * block_operator / np.sqrt(sizes[:, None] * sizes[None, :]),
        atol=config.tolerance,
    )

    adjacency = np.zeros_like(omega)
    for block in range(blocks):
        offset = block * component_size
        for left, right in config.component_edges:
            adjacency[offset + left, offset + right] = 1
            adjacency[offset + right, offset + left] = 1
    observed_degree = adjacency.sum(axis=1)
    assert np.all(observed_degree > 0)
    # This exact realization has positive probability under the specified DCSBM.
    assert np.all(omega[adjacency == 1] > 0)
    u = z * radius[:, None]
    sample_s = normalized(adjacency)
    values, vectors = np.linalg.eigh(sample_s)
    selected = np.argsort(np.abs(values))[-blocks:]
    uhat = vectors[:, selected]
    left, _, right = np.linalg.svd(uhat.T @ u)
    aligned = uhat @ (left @ right)
    sample_radius = np.linalg.norm(aligned, axis=1)
    directional_error = np.linalg.norm(
        aligned / sample_radius[:, None] - u / radius[:, None], axis=1
    )
    row_relative_error = np.linalg.norm(aligned - u, axis=1) / radius
    squared_radius_error = np.abs(sample_radius**2 / radius**2 - 1)
    np.testing.assert_allclose(normalized(omega) @ u, u, atol=config.tolerance)
    assert np.max(directional_error) < config.tolerance
    assert np.ptp(observed_degree) > 0
    assert np.max(squared_radius_error) > config.tolerance
    assert np.all(
        squared_radius_error <= 2 * row_relative_error + row_relative_error**2
        + config.tolerance
    )
    # Oracle calibration uses the true expected degree mass of each community.
    calibrated_degree = (masses * kappa)[membership] * sample_radius**2
    np.testing.assert_allclose(
        np.abs(calibrated_degree / delta - 1), squared_radius_error,
        atol=config.tolerance,
    )
    # For a full K-dimensional population space, the first-order contribution
    # from diagonal degree normalization is parallel to each population row.
    relative_degree_change = observed_degree / delta - 1
    projected_change = (
        np.eye(len(membership)) - u @ u.T
    ) @ (relative_degree_change[:, None] * u)
    block_average = z.T @ (theta_array * relative_degree_change) / masses
    radial_change = (
        relative_degree_change - block_average[membership]
    )[:, None] * u
    np.testing.assert_allclose(projected_change, radial_change, atol=config.tolerance)
    unit_rows = u / radius[:, None]
    tangent_change = projected_change - np.sum(
        projected_change * unit_rows, axis=1
    )[:, None] * unit_rows
    assert np.max(np.abs(tangent_change)) < config.tolerance
    raw_rows = [
        {
            "node": i,
            "community": int(membership[i]),
            "theta": float(theta_array[i]),
            "proxy_expected_degree": float(delta[i]),
            "observed_degree": int(observed_degree[i]),
            "direction_error": float(directional_error[i]),
            "relative_squared_radius_error": float(squared_radius_error[i]),
        }
        for i in range(len(membership))
    ]
    return {
        "scope": "Deterministic algebra checks and synthetic counterexample only",
        "numpy_version": np.__version__,
        "sympy_version": sp.__version__,
        "symbolic_identities": "passed",
        "parameter_translation": "passed",
        "first_order_normalization_is_radial": "passed",
        "counterexample": "K=2 disconnected population blocks; connected realizations within blocks",
        "max_direction_error": float(np.max(directional_error)),
        "raw_rows": raw_rows,
    }


def main() -> None:
    result = run_checks(Config())
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"PASS: parameter translation, radius/degree algebra, K=2 counterexample. {output}")


if __name__ == "__main__":
    main()
