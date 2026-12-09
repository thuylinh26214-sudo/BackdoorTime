#!/usr/bin/env python3
"""Paper A — GM-03B-11E Evidence Integrity Audit.

Read-only audit of GM-03B-11D candidate evidence.
It detects self-matches and separates implementation candidates from tests,
diagnostics, maintenance utilities, documentation, snapshots, and audit code.

This script does NOT certify semantic correctness or runtime behavior.
It does NOT modify source files, datasets, checkpoints, or prior experiments.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = ROOT / "experiments/paper_a_gm03b11d_full_plan_semantic_reconciliation_v1"
OUTPUT = ROOT / "experiments/paper_a_gm03b11e_evidence_integrity_audit_v1"

MATRIX = SOURCE_DIR / "implementation_gap_matrix.csv"
REPORT = SOURCE_DIR / "report.json"
INVENTORY = SOURCE_DIR / "source_inventory.json"

AUDIT_NAME_RE = re.compile(
    r"(^|/)(gm03b11[de]_[^/]*|.*semantic_reconciliation[^/]*|.*evidence_integrity[^/]*)\.py$",
    re.IGNORECASE,
)
TEST_PARTS = {"test", "tests", "testing"}
DIAGNOSTIC_PARTS = {"diagnostic", "diagnostics", "debug", "debugging", "analysis"}
MAINTENANCE_PARTS = {"maintenance", "tools", "utility", "utilities"}
DOC_SUFFIXES = {".md", ".rst", ".txt", ".pdf", ".ipynb"}
SNAPSHOT_PARTS = {"snapshot", "snapshots", "archive", "archives", "backup", "backups"}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def classify_source(rel: str) -> str:
    p = Path(rel)
    parts = {x.lower() for x in p.parts}
    low = rel.lower()
    if AUDIT_NAME_RE.search(low) or "audit" in p.stem.lower():
        return "AUDIT_OR_RECONCILIATION"
    if parts & SNAPSHOT_PARTS or low.startswith("research_tracker/"):
        return "SNAPSHOT_OR_ARCHIVE"
    if p.suffix.lower() in DOC_SUFFIXES:
        return "DOCUMENTATION"
    if parts & TEST_PARTS or p.name.lower().startswith("test_"):
        return "TEST"
    if parts & DIAGNOSTIC_PARTS or p.stem.lower().startswith(("diagnose_", "analyze_")):
        return "DIAGNOSTIC_OR_ANALYSIS"
    if parts & MAINTENANCE_PARTS:
        return "MAINTENANCE"
    if p.suffix.lower() == ".py":
        return "IMPLEMENTATION_CANDIDATE"
    return "OTHER"

def read_matrix():
    with MATRIX.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def parse_locations(value: str):
    out = []
    for item in (value or "").split(";"):
        item = item.strip()
        if not item:
            continue
        m = re.match(r"^(.*?):(\d+)$", item)
        if m:
            out.append((m.group(1), int(m.group(2))))
        else:
            out.append((item, None))
    return out

def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {OUTPUT}")
    for p in (MATRIX, REPORT, INVENTORY):
        if not p.is_file():
            raise FileNotFoundError(f"Required GM-03B-11D artifact missing: {p}")

    prior_report = json.loads(REPORT.read_text(encoding="utf-8"))
    prior_inventory = json.loads(INVENTORY.read_text(encoding="utf-8"))
    matrix = read_matrix()

    inventory_paths = {
        item.get("path") for item in prior_inventory
        if isinstance(item, dict) and item.get("path")
    }
    evidence_rows = []
    requirement_rows = []
    missing_locations = []
    self_matches = []

    for req in matrix:
        req_id = req.get("requirement_id", "")
        locations = parse_locations(req.get("candidate_source_locations", ""))
        req_rows = []
        for rel, line_no in locations:
            path = ROOT / rel
            role = classify_source(rel)
            exists = path.is_file()
            line_text = ""
            line_valid = False
            if exists and line_no is not None:
                try:
                    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if 1 <= line_no <= len(lines):
                        line_text = lines[line_no - 1].strip()
                        line_valid = True
                except OSError:
                    pass
            elif exists:
                line_valid = True

            is_self = role == "AUDIT_OR_RECONCILIATION"
            if is_self:
                self_matches.append({"requirement_id": req_id, "path": rel, "line": line_no})
            if not exists:
                missing_locations.append({"requirement_id": req_id, "path": rel, "line": line_no})

            eligible = (
                exists and line_valid and role == "IMPLEMENTATION_CANDIDATE"
                and rel in inventory_paths and not is_self
            )
            row = {
                "requirement_id": req_id,
                "path": rel,
                "line": line_no if line_no is not None else "",
                "source_exists": exists,
                "line_reference_valid": line_valid,
                "source_role": role,
                "self_match": is_self,
                "in_prior_source_inventory": rel in inventory_paths,
                "eligible_for_implementation_semantic_review": eligible,
                "source_line_excerpt": line_text[:500],
                "semantic_correctness": "NOT_ASSESSED",
                "runtime_correctness": "NOT_ASSESSED",
            }
            evidence_rows.append(row)
            req_rows.append(row)

        eligible_rows = [r for r in req_rows if r["eligible_for_implementation_semantic_review"]]
        self_rows = [r for r in req_rows if r["self_match"]]
        requirement_rows.append({
            "requirement_id": req_id,
            "plan_reference": req.get("plan_reference", ""),
            "candidate_location_count": len(req_rows),
            "valid_implementation_candidate_count": len(eligible_rows),
            "self_match_count": len(self_rows),
            "missing_location_count": sum(not r["source_exists"] for r in req_rows),
            "integrity_status": (
                "SELF_MATCH_ONLY_OR_NO_IMPLEMENTATION_CANDIDATE"
                if not eligible_rows else
                "IMPLEMENTATION_CANDIDATES_REQUIRE_SEMANTIC_REVIEW"
            ),
            "certified_complete": False,
        })

    counts = {}
    for row in evidence_rows:
        counts[row["source_role"]] = counts.get(row["source_role"], 0) + 1

    checks = {
        "prior_gm03b11d_report_loaded": True,
        "prior_implementation_gap_matrix_loaded": True,
        "prior_source_inventory_loaded": True,
        "self_matches_detected_and_flagged": all(x["path"] for x in self_matches),
        "audit_code_excluded_from_implementation_candidates": all(
            not r["eligible_for_implementation_semantic_review"]
            for r in evidence_rows if r["self_match"]
        ),
        "semantic_completion_not_inferred_from_static_matches": all(
            not r["certified_complete"] for r in requirement_rows
        ),
    }

    report = {
        "experiment": "GM03B11E",
        "title": "Evidence Integrity Audit",
        "status": "AUDIT_COMPLETE_WITH_REVIEW_REQUIRED" if all(checks.values()) else "AUDIT_REQUIRES_REVIEW",
        "scope": "Read-only integrity review of GM03B11D static candidate evidence.",
        "source_report_status": prior_report.get("status"),
        "plan_requirement_count": len(requirement_rows),
        "requirements_with_implementation_candidates": sum(
            r["valid_implementation_candidate_count"] > 0 for r in requirement_rows
        ),
        "requirements_with_self_matches": sum(r["self_match_count"] > 0 for r in requirement_rows),
        "requirements_certified_complete": 0,
        "candidate_location_count": len(evidence_rows),
        "self_match_count": len(self_matches),
        "missing_location_count": len(missing_locations),
        "source_role_counts": counts,
        "checks": checks,
        "authorization": {
            "source_modified": False,
            "dataset_modified": False,
            "checkpoint_modified": False,
            "optimizer_executed": False,
            "victim_training": False,
        },
        "next_stage": (
            "Manually inspect implementation candidates requirement-by-requirement; "
            "then resolve GM-03B-12 decisions. No optimizer authorization is implied."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)
    def write_csv(name, rows, fields):
        with (OUTPUT / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write_csv("evidence_integrity_matrix.csv", evidence_rows, [
        "requirement_id", "path", "line", "source_exists", "line_reference_valid",
        "source_role", "self_match", "in_prior_source_inventory",
        "eligible_for_implementation_semantic_review", "source_line_excerpt",
        "semantic_correctness", "runtime_correctness"
    ])
    write_csv("requirement_integrity_summary.csv", requirement_rows, [
        "requirement_id", "plan_reference", "candidate_location_count",
        "valid_implementation_candidate_count", "self_match_count",
        "missing_location_count", "integrity_status", "certified_complete"
    ])
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUTPUT / "run_status.txt").write_text(report["status"] + "\n", encoding="utf-8")
    manifest = {
        "experiment": "GM03B11E",
        "inputs": {p.name: sha256_file(p) for p in (MATRIX, REPORT, INVENTORY)},
        "outputs": {
            p.name: sha256_file(p) for p in OUTPUT.iterdir() if p.is_file()
        },
    }
    (OUTPUT / "sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=" * 72)
    print("PAPER A — GM-03B-11E EVIDENCE INTEGRITY AUDIT")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("OUTPUT:", OUTPUT)
    print("=" * 72)

if __name__ == "__main__":
    main()
