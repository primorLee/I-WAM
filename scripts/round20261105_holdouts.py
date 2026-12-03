"""Shared task holdouts for every stage of the 2026-11-05 I-WAM round.

This filter only removes the two preregistered task families. Original source
splits remain unchanged. Missing assets must be handled separately and must
never become an implicit reason to shrink the training cohort.
"""
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re

POLICY_VERSION = "iwam-round20261105-task-holdouts-v1"
HOLDOUT_ALIASES = {
    "grab_to_plate2_and_pull_v1": "place_then_pull",
    "place_then_pull": "place_then_pull",
    "pull_plate_grab_cube": "pull_plate_grab_cube",
}
_ID_KEYS = frozenset(("task", "task_name", "task_id", "episode", "episode_id", "source", "source_original", "source_relative", "folder", "file", "path"))
_NESTED_KEYS = frozenset(("human_row", "source_reference", "source_metadata", "metadata", "human", "robot"))


def _task_in_text(value):
    # Exact path/episode components prevent e.g. pull_then_place from matching.
    components = re.split(r"[/\\]|__", str(value).replace("\\", "/"))
    for component in components:
        component = re.sub(r"\.(?:hdf5|h5|pt|npz|json)$", "", component)
        if component in HOLDOUT_ALIASES:
            return HOLDOUT_ALIASES[component]
    return None


def heldout_task(row):
    """Return the canonical held-out task, including nested demo references."""
    if isinstance(row, (str, Path)):
        return _task_in_text(row)
    if not isinstance(row, Mapping):
        raise TypeError("Task holdout rows must be mappings or source identifiers")
    for key, value in row.items():
        if key in _ID_KEYS and isinstance(value, (str, Path)):
            match = _task_in_text(value)
            if match:
                return match
        elif key in _NESTED_KEYS and isinstance(value, Mapping):
            match = heldout_task(value)
            if match:
                return match
    return None


def manifest_sha256(rows):
    """Hash the exact ordered retained records, including source identities."""
    raw = json.dumps(list(rows), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _counts(rows):
    return dict(sorted(Counter(str(r.get("split", "unspecified")) if isinstance(r, Mapping) else "unspecified" for r in rows).items()))


def filter_holdouts(rows, *, stage, source, audit_path=None):
    """Return (retained rows, auditable exclusion receipt); never change splits."""
    rows = list(rows)
    retained, removed = [], []
    for row in rows:
        match = heldout_task(row)
        if match:
            removed.append({"task_holdout": match, "record": row})
        else:
            retained.append(row)
    audit = {
        "schema": POLICY_VERSION,
        "stage": str(stage), "source": str(source),
        "policy": "Exclude both preregistered task families from all model-fitting and feature/label preparation cohorts; preserve original splits.",
        "aliases": HOLDOUT_ALIASES,
        "input_episodes": len(rows), "removed_episodes": len(removed), "remaining_episodes": len(retained),
        "input_counts": _counts(rows), "remaining_counts": _counts(retained),
        "removed_counts": _counts([r["record"] for r in removed]),
        "removed_by_task": dict(sorted(Counter(r["task_holdout"] for r in removed).items())),
        "input_manifest_sha256": manifest_sha256(rows),
        "remaining_manifest_sha256": manifest_sha256(retained),
        "removed_manifest_sha256": manifest_sha256(removed),
        "removed": removed,
    }
    if audit_path is not None:
        path = Path(audit_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        temporary.replace(path)
    return retained, audit


def assert_no_holdouts(rows):
    bad = [(i, heldout_task(row)) for i, row in enumerate(rows) if heldout_task(row)]
    if bad:
        raise ValueError(f"Preregistered task holdouts leaked into training data: {bad[:8]}")
