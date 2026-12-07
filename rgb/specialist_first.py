"""Route an existing V8/Extent result to either a specialist or Evidence.

Install after the original EARLY_MAXIMIN hooks.  All input queries remain
available to the original image/context and same-image logic.  Target keys
only restrict the new same-query Extent, Evidence and specialist work.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


VERSION = "specialist_first_pre_evidence_baseline_v1"
ACTIVE_TASKS = frozenset({"identity", "plural", "extent", "ordinal"})
KNOWN_TASKS = ACTIVE_TASKS | {"part", "relation"}


def _digest(value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class SpecialistFirstController:
    def __init__(self, original, target_keys, output_dir):
        if isinstance(target_keys, (str, bytes)):
            raise TypeError("target_keys must contain query IDs, not a string")
        keys = list(target_keys)
        if not keys or any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("A non-empty collection of query IDs is required")
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate target query IDs")
        self.target_keys = frozenset(keys)
        self.output_dir = Path(output_dir).resolve()
        self.frozen_plan = None
        self.routing_inputs = None
        self.identity = None

        if getattr(original, "_maximin_controller", None) is None:
            raise RuntimeError("Install original EARLY_MAXIMIN before this hook")
        required = (
            "build_extent_plan", "build_evidence_plan", "build_specialist_plan",
        )
        for name in required:
            if not callable(getattr(original, name, None)):
                raise RuntimeError("Original entry is missing callable " + name)
        self.old_extent = original.build_extent_plan
        self.old_evidence = original.build_evidence_plan
        self.old_specialist = original.build_specialist_plan

        source = Path(getattr(original, "__file__", ""))
        if not source.is_file():
            raise RuntimeError("Original module must have an on-disk source file")
        self.identity = {
            "version": VERSION,
            "target_keys": sorted(self.target_keys),
            "target_count": len(self.target_keys),
            "target_keys_sha256": _digest(sorted(self.target_keys)),
            "active_specialist_tasks": sorted(ACTIVE_TASKS),
            "original_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "hook_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        identity_path = self.output_dir / "00_SPECIALIST_FIRST_IDENTITY.json"
        if identity_path.exists():
            if _read(identity_path) != self.identity:
                raise RuntimeError(
                    "Changed routing targets or code; use a new output directory"
                )
        else:
            _atomic_json(identity_path, self.identity)

    def _check_queries(self, queries):
        if not isinstance(queries, dict) or not queries:
            raise ValueError("Expected the complete original query mapping")
        missing = self.target_keys - set(queries)
        if missing:
            raise ValueError("Target queries are absent: " + str(sorted(missing)[:10]))

    def _check_plan(self, plan, queries):
        if not isinstance(plan, dict) or not set(plan).issubset(queries):
            raise ValueError("Original plan has an invalid query ID mapping")

    def extent_plan(self, queries, four, state):
        self._check_queries(queries)
        plan = self.old_extent(queries, four, state)
        self._check_plan(plan, queries)
        kept = {key: row for key, row in plan.items() if key in self.target_keys}
        _atomic_json(self.output_dir / "00_SPECIALIST_FIRST_EXTENT_KEYS.json", {
            "version": VERSION,
            "queries_sha256": _digest(queries),
            "target_count": len(self.target_keys),
            "eligible_count": len(kept),
            "eligible_keys": sorted(kept),
            "plan_sha256": _digest(kept),
        })
        return kept

    def evidence_plan(self, base, queries, state, four, baseline, routes):
        self._check_queries(queries)
        if not isinstance(baseline, dict) or set(baseline) != set(queries):
            raise ValueError("Pre-Evidence baseline must cover the complete query set")
        original_evidence = self.old_evidence(
            base, queries, state, four, baseline, routes,
        )
        original_specialists = self.old_specialist(
            base, queries, state, four, baseline,
        )
        self._check_plan(original_evidence, queries)
        self._check_plan(original_specialists, queries)
        for key, row in original_specialists.items():
            if row.get("task") not in KNOWN_TASKS:
                raise ValueError("Unknown specialist task for " + key)
            if row.get("baseline") != baseline[key].get("bbox"):
                raise ValueError("Specialist plan has a different baseline at " + key)
        active = {
            key: copy.deepcopy(row)
            for key, row in original_specialists.items()
            if key in self.target_keys and row["task"] in ACTIVE_TASKS
        }
        eligible = {
            key: copy.deepcopy(row)
            for key, row in original_evidence.items()
            if key in self.target_keys
        }
        evidence = {key: row for key, row in eligible.items() if key not in active}
        routing_inputs = {
            "queries_sha256": _digest(queries),
            "pre_evidence_baseline_sha256": _digest(baseline),
            "four_variants_sha256": _digest(four),
            "routes_sha256": _digest(routes),
            "active_specialist_plan_sha256": _digest(active),
            "filtered_evidence_plan_sha256": _digest(evidence),
        }
        report = {
            "version": VERSION,
            "identity_sha256": _digest(self.identity),
            "routing_inputs": routing_inputs,
            "query_count": len(queries),
            "target_count": len(self.target_keys),
            "evidence_eligible_before_split": len(eligible),
            "evidence_kept": len(evidence),
            "evidence_skipped_for_specialist": len(set(eligible) & set(active)),
            "specialist_count": len(active),
            "specialist_task_counts": dict(Counter(row["task"] for row in active.values())),
            "specialist_outside_evidence": len(set(active) - set(eligible)),
            "specialist_keys": sorted(active),
            "evidence_keys": sorted(evidence),
            "specialist_plan": active,
            "reference_loaded": False,
            "policy": "freeze active specialist plan on pre-Evidence boxes; no Evidence on these keys",
        }
        plan_path = self.output_dir / "00_SPECIALIST_FIRST_ROUTING.json"
        if plan_path.exists():
            previous = _read(plan_path)
            if (previous.get("version") != VERSION
                    or previous.get("identity_sha256") != report["identity_sha256"]
                    or previous.get("routing_inputs") != routing_inputs
                    or previous.get("specialist_plan") != active
                    or previous.get("evidence_keys") != report["evidence_keys"]):
                raise RuntimeError(
                    "Pre-Evidence inputs or frozen routing changed; use a new output directory"
                )
        if self.routing_inputs is not None and self.routing_inputs != routing_inputs:
            raise RuntimeError("Routing inputs changed during the current run")
        self.frozen_plan = copy.deepcopy(active)
        self.routing_inputs = routing_inputs
        _atomic_json(plan_path, report)
        print(
            "[specialist-first] targets=" + str(len(self.target_keys))
            + " specialist=" + str(len(active))
            + " Evidence=" + str(len(evidence))
            + " overlap_skipped=" + str(report["evidence_skipped_for_specialist"]),
            flush=True,
        )
        return evidence

    def specialist_plan(self, base, queries, state, four, baseline):
        self._check_queries(queries)
        if self.frozen_plan is None or self.routing_inputs is None:
            raise RuntimeError("Build Evidence routing before the specialist plan")
        if _digest(queries) != self.routing_inputs["queries_sha256"]:
            raise ValueError("Query inputs changed after routing")
        if not isinstance(baseline, dict) or set(baseline) != set(queries):
            raise ValueError("Post-Evidence baseline must cover the complete query set")
        for key, row in self.frozen_plan.items():
            if baseline[key].get("bbox") != row["baseline"]:
                raise RuntimeError("Evidence changed a specialist-only baseline: " + key)
            if baseline[key].get("query") != queries[key].get("query"):
                raise ValueError("Specialist query metadata changed: " + key)
        return copy.deepcopy(self.frozen_plan)


def install(original, target_keys, output_dir):
    """Install the one-path routing experiment on an already bootstrapped engine."""
    existing = getattr(original, "_specialist_first_controller", None)
    if existing is not None:
        if (isinstance(target_keys, (str, bytes))
                or frozenset(target_keys) != existing.target_keys
                or Path(output_dir).resolve() != existing.output_dir):
            raise RuntimeError("Specialist-first is already installed for another run")
        return existing
    controller = SpecialistFirstController(original, target_keys, output_dir)

    @functools.wraps(controller.old_extent)
    def extent(queries, four, state):
        return controller.extent_plan(queries, four, state)

    @functools.wraps(controller.old_evidence)
    def evidence(base, queries, state, four, baseline, routes):
        return controller.evidence_plan(base, queries, state, four, baseline, routes)

    @functools.wraps(controller.old_specialist)
    def specialists(base, queries, state, four, baseline):
        return controller.specialist_plan(base, queries, state, four, baseline)

    original.build_extent_plan = extent
    original.build_evidence_plan = evidence
    original.build_specialist_plan = specialists
    original._specialist_first_controller = controller
    return controller
