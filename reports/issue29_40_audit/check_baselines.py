"""Reproduce issue 40 without changing frozen data or training embeddings.

Use the pinned PR35 environment documented in
analysis/negative_sampling_control_requirements.txt. Run:
python3 reports/issue29_40_audit/check_baselines.py --corrected-root PATH
PATH is a checkout of PR35 or a descendant containing its corrected results.
Outputs: baseline_audit.json beside this script, including all nine curve scores,
45 replicate-specific scores, source hashes and dependency versions. All model
settings come from the original frozen protocol; comparisons are post hoc.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--corrected-root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "scripts"))
    import prospective_norm_turnover as base

    original = args.root / "results/prospective_validation"
    corrected = args.corrected_root / "results/negative_sampling_revalidation"
    base.verify_frozen_state(
        original, args.root / "analysis/prospective_validation_protocol.md"
    )
    historical = base.load_json(original / "summary.json")
    assert (
        base.sha256_file(original / "outcomes.jsonl") == historical["outcomes_sha256"]
    )
    for name, digest in base.load_json(corrected / "completion.json").items():
        assert base.sha256_file(corrected / name) == digest, name
    parameters = base.load_json(original / "protocol.json")["model"]["parameters"]
    assert parameters == base.MODEL_PARAMETERS
    report: dict[str, Any] = {
        "status": (
            "post hoc; original frozen results unchanged; corrected arms retrospective"
        ),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "gensim")
        },
        "model_parameters": parameters,
        "source_sha256": {},
        "datasets": {},
    }

    def features(rows: list[dict[str, Any]], kind: str) -> np.ndarray:
        columns = {
            "pairs_kl": ("realized_positive_pairs", "context_kl"),
            "degree_threshold": ("degree", "threshold"),
            "pairs": ("realized_positive_pairs",),
            "kl": ("context_kl",),
            "degree": ("degree",),
        }[kind]
        return np.column_stack(
            [
                np.asarray([row[column] for row in rows])
                if column == "context_kl"
                else np.log([row[column] for row in rows])
                for column in columns
            ]
        )

    for label, directory, arm in (
        ("historical", original, None),
        ("corrected_retained_noise", corrected, "retained"),
        ("corrected_raw_noise", corrected, "raw"),
    ):
        calibration = base.load_jsonl(directory / "calibration.jsonl")
        targets = base.load_jsonl(directory / "outcomes.jsonl")
        frozen = base.load_jsonl(directory / "frozen_predictions.jsonl")
        for filename in (
            "calibration.jsonl",
            "outcomes.jsonl",
            "frozen_predictions.jsonl",
        ):
            report["source_sha256"][f"{label}/{filename}"] = base.sha256_file(
                directory / filename
            )
        target_keys = [base.prediction_key(row) for row in targets]
        assert len(set(target_keys)) == len(target_keys)
        frozen_by_key = {base.prediction_key(row): row for row in frozen}
        assert set(target_keys) == set(frozen_by_key)
        assert not set(row["family"] for row in calibration) & set(
            row["family"] for row in targets
        )
        comparisons = {}
        for kind in ("pairs_kl", "degree_threshold", "pairs", "kl", "degree"):
            rows = [dict(row) for row in targets]
            refit_difference = {}
            for response in base.RESPONSES:
                field = f"{arm}_{response}" if arm else response
                predicted_field = f"predicted_{field}"
                model = ExtraTreesRegressor(**parameters)
                model.fit(
                    features(calibration, kind), [row[field] for row in calibration]
                )
                prediction = model.predict(features(targets, kind))
                if kind == "pairs_kl":
                    saved = np.array(
                        [frozen_by_key[key][predicted_field] for key in target_keys]
                    )
                    np.testing.assert_array_equal(
                        saved, [row[predicted_field] for row in targets]
                    )
                    refit_difference[response] = float(
                        np.max(np.abs(prediction - saved))
                    )
                    prediction = (
                        saved  # Evaluate the original predictions, never replace them.
                    )
                for row, value in zip(rows, prediction, strict=True):
                    row[response] = row[field]
                    row[f"predicted_{response}"] = float(value)
            summary = base.evaluation_summary(rows)
            for response, curve_field in (
                ("raw_norm", "curves"),
                ("balanced_norm", "balanced_norm_curves"),
            ):
                scores = [record["node_spearman"] for record in summary[curve_field]]
                summary[f"{response}_within_curve"] = {
                    "median": float(np.median(scores)),
                    "min": min(scores),
                    "max": max(scores),
                }
                replicates = []
                for family in base.TARGET_REPLICATES:
                    for threshold in base.THRESHOLDS:
                        for replicate in base.TARGET_REPLICATES[family]:
                            local = [
                                r
                                for r in rows
                                if (r["family"], r["threshold"], r["replicate"])
                                == (family, threshold, replicate)
                            ]
                            score = base.safe_spearman(
                                np.array([r[response] for r in local]),
                                np.array([r[f"predicted_{response}"] for r in local]),
                            )
                            replicates.append(
                                {
                                    "family": family,
                                    "threshold": threshold,
                                    "replicate": replicate,
                                    "spearman": score,
                                }
                            )
                summary[f"{response}_replicates"] = replicates
            summary["refit_max_abs_difference_from_frozen"] = refit_difference
            comparisons[kind] = summary
            print(
                label,
                kind,
                json.dumps(
                    {
                        "criteria": summary["criteria"],
                        "all_pass": summary["all_primary_criteria_passed"],
                        "within": summary["raw_norm_within_curve"],
                        "refit_delta": refit_difference,
                    }
                ),
                flush=True,
            )
        report["datasets"][label] = comparisons
    for path in (Path(__file__), args.root / "scripts/prospective_norm_turnover.py"):
        report["source_sha256"][str(path.relative_to(args.root))] = base.sha256_file(
            path
        )
    Path(__file__).with_name("baseline_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
