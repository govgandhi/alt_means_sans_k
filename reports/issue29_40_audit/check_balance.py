"""Replay the 20 PR36 Gensim controls and measure native factor balance.

Use the pinned, patched PR35 environment. Run:
python3 reports/issue29_40_audit/check_balance.py --source-root PATH
PATH is the PR36 checkout containing results/subsampling_origin. All experimental
settings and seeds come from that source, and every regenerated factor hash must
match its recorded value. No original result is overwritten. Output balance_audit.json
contains initial/final balance and node norm discrepancies for every original condition.
This audits the corrected Gensim pipeline, not the separate mini-batch implementation.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits


def measures(center: np.ndarray, context: np.ndarray) -> dict[str, Any]:
    from simulate_norm_frequency import balanced_left_norm

    left, right = center.T @ center, context.T @ context
    raw = np.linalg.norm(center, axis=1)
    balanced = balanced_left_norm(center, context)
    return {
        "imbalance_frobenius": float(np.linalg.norm(left - right)),
        "relative_imbalance": float(
            np.linalg.norm(left - right) / np.linalg.norm(left)
        ),
        "relative_norm_l2_difference": float(
            np.linalg.norm(raw - balanced) / np.linalg.norm(raw)
        ),
        "node_relative_norm_difference": ((raw - balanced) / raw).tolist(),
        "raw_norm": raw.tolist(),
        "balanced_norm": balanced.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root / "scripts"))
    import check_subsampling_origin as source

    config = source.Config(root=args.source_root)
    directory = config.root / config.output
    plan = json.loads((directory / "plan.json").read_text())
    actual_config = {
        k: v for k, v in asdict(config).items() if k not in {"root", "output"}
    }
    assert json.loads(json.dumps(actual_config)) == plan["config"]
    for name, version in plan["packages"].items():
        assert importlib.metadata.version(name) == version, name
    for filename, digest in plan["source_sha256"].items():
        assert source.sha256(config.root / filename) == digest, filename
    for filename, digest in json.loads(
        (directory / "completion.json").read_text()
    ).items():
        assert source.sha256(directory / filename) == digest, filename
    assert source.blas_check() == plan["blas_check"]
    references = {
        (r["seed"], r["threshold"]): r
        for r in json.loads((directory / "checks.json").read_text())
    }
    report: dict[str, Any] = {
        "scope": "deterministic replay of corrected PR36 Gensim controls",
        "config": plan["config"],
        "packages": plan["packages"],
        "source_plan_sha256": source.sha256(directory / "plan.json"),
        "source_checks_sha256": source.sha256(directory / "checks.json"),
        "audit_script_sha256": source.sha256(Path(__file__)),
        "conditions": [],
    }
    training = config.training
    with threadpool_limits(limits=1):
        for seed in range(training.seeds):
            graph = source.configuration_graph(
                training.nodes, training.attachment, seed
            )
            adjacency, neighbors, degree = source.graph_arrays(graph)
            walks, counts = source.sample_walks(
                neighbors,
                degree / degree.sum(),
                training.nodes * training.walks_per_node,
                training.walk_length,
                np.random.default_rng(seed + config.walk_seed_offset),
            )
            for threshold in config.thresholds:
                reference = references[seed, threshold]
                assert source.digest_array(adjacency) == reference["graph_sha256"]
                assert source.digest_walks(walks) == reference["walks_sha256"]
                assert source.digest_array(counts) == reference["counts_sha256"]
                model = source.make_model(walks, config, threshold, seed)
                assert source.signature(model) == reference["initial"]
                slots = np.array(
                    [model.wv.key_to_index[n] for n in range(training.nodes)]
                )
                initial = measures(
                    model.wv.vectors[slots].astype(float),
                    model.syn1neg[slots].astype(float),
                )
                effective, raw = source.train_checked(model, walks)
                assert (effective, raw) == (
                    reference["effective_tokens"],
                    reference["raw_tokens"],
                )
                center = model.wv.vectors[slots].astype(float)
                context = model.syn1neg[slots].astype(float)
                assert source.digest_array(center) == reference["input_sha256"]
                assert source.digest_array(context) == reference["output_sha256"]
                final = measures(center, context)
                report["conditions"].append(
                    {
                        "seed": seed,
                        "threshold": threshold,
                        "factor_hashes_match": True,
                        "initial": initial,
                        "final": final,
                    }
                )
                print(
                    seed,
                    threshold,
                    "balance",
                    final["relative_imbalance"],
                    "norm_difference",
                    final["relative_norm_l2_difference"],
                    flush=True,
                )
    assert len(report["conditions"]) == len(references)
    Path(__file__).with_name("balance_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
