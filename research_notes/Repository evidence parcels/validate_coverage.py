"""Validate the evidence catalog against audited source manifests and tracked notebooks.

Run from any directory with Python 3.10+:
  python3 'research_notes/Repository evidence parcels/validate_coverage.py'

Inputs: this folder's three coverage manifests and the Markdown catalog in reports/.
Outputs: parcel_index.json and coverage_summary.json beside this script. No notebook,
manuscript, experiment, or Git state is changed. Uses stdlib only; no randomness.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


CARD_MAP = {
    "P01": ["T01", "T02"],
    "P02": ["G12", "T10"],
    "P03": ["T07", "G14"],
    "P04": ["T09", "E15"],
    "P05": ["T03"],
    "P06": ["T04", "E10"],
    "P07": ["T05", "T06"],
    "P08": ["T08"],
    "P09": ["E01"],
    "P10": ["E02", "E03", "E04"],
    "P11": ["E06"],
    "P12": ["E07"],
    "P13": ["E08", "E09"],
    "P14": ["E11"],
    "P15": ["E12"],
    "P16": ["E13", "E14"],
    "P17": ["V01", "E05"],
    "P18": ["C01", "C03"],
    "P19": ["C02"],
    "P20": ["C04"],
    "P21": ["C05"],
    "P22": ["C06", "G01"],
    "P23": ["C07", "C08"],
    "P24": ["C09", "G03"],
    "P25": ["C10"],
    "P26": ["C11"],
    "P27": ["C12", "G02"],
    "P28": ["G04"],
    "P29": ["G05"],
    "P30": ["G06", "G07", "G08"],
    "P31": ["G09"],
    "P32": ["G10"],
    "P33": ["G11"],
    "P34": ["G13"],
    "P35": ["G15"],
}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    folder = Path(__file__).resolve().parent
    root = folder.parent.parent
    report = root / "reports/Repository evidence parcels.md"
    text = report.read_text()
    clustering = json.loads((folder / "coverage_clustering.json").read_text())
    geometry = json.loads((folder / "coverage_geometry.json").read_text())
    current = json.loads((folder / "coverage_current.json").read_text())
    manifests = {"clustering": clustering, "geometry": geometry}
    reverse = {card: parcel for parcel, cards in CARD_MAP.items() for card in cards}
    expected_cards = {
        *(f"C{i:02}" for i in range(1, 13)),
        *(f"G{i:02}" for i in range(1, 16)),
        *(f"T{i:02}" for i in range(1, 11)),
        *(f"E{i:02}" for i in range(1, 16)),
        "V01",
    }
    errors: list[str] = []
    headings = dict(re.findall(r"^### (P\d{2}) — (.+)$", text, re.M))
    index_rows = {}
    for match in re.finditer(r"^\| (P\d{2}) \| (.+?) \| (.+?) \| (.+?) \|$", text, re.M):
        pid, claim, use, status = match.groups()
        index_rows[pid] = {"claim": claim, "use": use, "status": status}
    if set(CARD_MAP) != set(headings) or set(CARD_MAP) != set(index_rows):
        errors.append("Parcel map, full index, and card headings do not agree")
    all_cards = [card for cards in CARD_MAP.values() for card in cards]
    if set(all_cards) != expected_cards or len(all_cards) != len(set(all_cards)):
        errors.append("Source cards missing, duplicated, or unknown in map")

    tracked = set(subprocess.check_output(
        ["git", "ls-files", "--", "*.ipynb"], cwd=root, text=True
    ).splitlines())
    notebook_rows = []
    cell_totals = {}
    for group, manifest in manifests.items():
        total = 0
        for item in manifest["notebooks"]:
            path = root / item["path"]
            if not path.exists():
                errors.append(f"Missing notebook: {item['path']}")
                continue
            raw = path.read_bytes()
            cells = json.loads(raw)["cells"]
            total += len(cells)
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                errors.append(f"Notebook changed since audit: {item['path']}")
            inspected = item.get("cells_inspected", [])
            if inspected != list(range(len(cells))):
                errors.append(f"Incomplete cell coverage: {item['path']}")
            source_cards = item.get("parcel_ids", [])
            if not source_cards and not item.get("disposition"):
                errors.append(f"Missing disposition: {item['path']}")
            unknown = set(source_cards) - expected_cards
            if unknown:
                errors.append(f"Unknown source cards {unknown}: {item['path']}")
            notebook_rows.append({
                "path": item["path"], "group": group, "cells": len(cells),
                "source_cards": source_cards,
                "parcels": sorted({reverse[c] for c in source_cards if c in reverse}),
                "disposition": item.get("disposition", ""),
            })
        cell_totals[group] = total
    covered = [row["path"] for row in notebook_rows]
    missing = sorted(tracked - set(covered))
    extra = sorted(set(covered) - tracked)
    duplicate = sorted(path for path, count in Counter(covered).items() if count > 1)
    if missing or extra or duplicate:
        errors.append("Tracked notebook inventory does not match audit union")

    family_rows = []
    source_root = Path(current["source_root"])
    for item in current["result_families"]:
        missing_files = [name for name in item["files"] if not (source_root / name).exists()]
        if missing_files:
            errors.append(f"Missing result files: {missing_files}")
        family_rows.append({
            "family": item["family"], "status": item["status"],
            "source_cards": item["parcel_ids"],
            "parcels": sorted({reverse[c] for c in item["parcel_ids"]}),
            "file_count": len(item["files"]), "missing_files": missing_files,
        })

    parcels = []
    for pid, cards in CARD_MAP.items():
        notes = sorted({
            "parcels_clustering.md" if c.startswith("C") else
            "parcels_geometry.md" if c.startswith("G") else "parcels_current.md"
            for c in cards
        })
        parcels.append({
            "id": pid, "title": headings.get(pid), **index_rows.get(pid, {}),
            "source_cards": cards, "evidence_notes": [str(folder / name) for name in notes],
            "notebooks": [r["path"] for r in notebook_rows if pid in r["parcels"]],
            "result_families": [r["family"] for r in family_rows if pid in r["parcels"]],
        })
    write_json(folder / "parcel_index.json", {
        "report": str(report), "parcel_count": len(parcels),
        "source_card_count": len(all_cards), "parcels": parcels,
        "source_card_to_parcel": reverse,
    })

    # Summary is a linked output of this validator; create it before link checking.
    summary_path = folder / "coverage_summary.json"
    write_json(summary_path, {})
    local_links = re.findall(r"\]\(<(/[^>]+)>\)", text)
    plain_links = re.findall(r"\]\((/[^)]+)\)", text)
    link_targets = sorted(set(local_links + plain_links))
    missing_links = [target for target in link_targets if not Path(target).exists()]
    if missing_links:
        errors.append("Report contains missing local link targets")
    summary = {
        "validation_passed": not errors, "errors": errors,
        "scope": "All tracked project notebooks; vendor dependencies and duplicate worktree copies excluded. Associated audited scripts and 16 modern result families. Not every external checkpoint or Git revision.",
        "report": str(report), "source_checkout_for_modern_results": str(source_root),
        "tracked_notebook_count": len(tracked), "covered_notebook_count": len(covered),
        "notebook_groups": {k: len(v["notebooks"]) for k, v in manifests.items()},
        "cell_counts": cell_totals, "total_cells": sum(cell_totals.values()),
        "missing_notebooks": missing, "extra_notebooks": extra, "duplicate_notebooks": duplicate,
        "parcel_count": len(parcels), "mapped_source_cards": len(all_cards),
        "result_family_count": len(family_rows), "notebooks": notebook_rows,
        "result_families": family_rows,
        "report_link_target_count": len(link_targets), "missing_report_links": missing_links,
        "report_word_count": len(text.split()),
    }
    write_json(summary_path, summary)
    print(json.dumps({k: summary[k] for k in [
        "validation_passed", "errors", "tracked_notebook_count", "covered_notebook_count",
        "cell_counts", "total_cells", "parcel_count", "mapped_source_cards",
        "result_family_count", "report_link_target_count", "missing_report_links",
        "report_word_count",
    ]}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
