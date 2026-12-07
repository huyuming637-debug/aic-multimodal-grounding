import math
from pathlib import Path
import re
from types import SimpleNamespace

from . import camera_review, camera_roster, client, depth_client, depth_tools
from . import ir_agent, ir_seed, named_policy, named_review
from .camera_semantics import classify
from .scope import camera_scope, named_scope


def _box(values):
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("Expected normalized XYXY coordinates.")
    if not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Coordinates must be finite numbers from 0 through 1.")
    if values[0] >= values[2] or values[1] >= values[3]:
        raise ValueError("Empty or reversed input box.")
    return list(values)


def _result(bbox, action, reason="", status="success", **extra):
    return {"bbox": _box(bbox), "action": action, "status": status, "reason": reason, **extra}


class ModalRunner:
    def __init__(
        self, image_root, output_dir, api_base, model="qwen3.8-27b-fp8", timeout=480, retries=1
    ):
        self.image_root = Path(image_root).resolve()
        self.output_dir = Path(output_dir)
        if retries < 0 or timeout <= 0:
            raise ValueError("Invalid retry or timeout value.")
        self.options = dict(api_base=api_base, model=model, timeout=timeout, retries=retries)

    def _args(self, stage, key, row):
        if not isinstance(key, str) or not re.fullmatch(r"[\w.-]+", key) or key in {".", ".."}:
            raise ValueError("Invalid question key.")
        if not isinstance(row.get("query"), str) or not row["query"].strip():
            raise ValueError("Missing target expression.")
        return SimpleNamespace(out=self.output_dir / stage, **self.options)

    def _depth(self, row):
        rgb, _ = client.read_input(self.image_root, row["visible"])
        path = (self.image_root / row["depth"]).resolve()
        path.relative_to(self.image_root)
        raw, display, legend = depth_tools.load_tensor_and_view(path)
        if rgb.size != display.size:
            raise ValueError("RGB and depth dimensions disagree.")
        return rgb, display, raw, legend

    def infrared(self, key, row):
        args = self._args("infrared", key, row)
        rgb, _ = client.read_input(self.image_root, row["visible"])
        ir, _ = client.read_input(self.image_root, row["infrared"])
        initial = client.Model(args, key)
        try:
            seed = ir_seed.locate_pair(initial, row["query"], rgb, ir)
        finally:
            initial.session.close()
        agent = {
            "route": None,
            "tool_calls": [],
            "candidates_1000": dict(seed["candidates_1000"]),
            "ranking_conflict_reason": None,
            "evidence_summary": {
                "enumerated_candidate_ids": [],
                "compared_candidate_ids": [],
                "n_samples": 0,
                "n_object_candidates": None,
                "n_distinct_objects_compared": None,
                "all_object_candidates_sampled": None,
                "single_visible_object": None,
            },
        }
        reviewer = ir_agent.Client(args, key)
        private = []
        try:
            ir_agent.follow(reviewer, row, rgb, ir, agent, private)
            return _result(agent["bbox"], agent["action"], agent["reason"], evidence=agent)
        except Exception as exc:
            return _result(seed["bbox"], "fallback_seed", str(exc), "failed", evidence=agent)
        finally:
            reviewer.session.close()

    def named_distance(self, key, row, incoming_bbox):
        args = self._args("named_distance", key, row)
        box = _box(incoming_bbox)
        if not named_scope(row["query"]):
            return _result(box, "KEEP", "outside_named_distance_scope")
        rgb, display, raw, legend = self._depth(row)
        reviewer = depth_client.Client(args, key, legend)
        try:
            review = named_review.run_review(reviewer, row["query"], rgb, display, raw, box)
            chosen, referral = named_policy.route(
                {**row, "key": key, "mainline_bbox": box, "v1": review}
            )
            reason = review["reason"]
            if chosen == box and referral is None and review["action"] == "SWITCH" and review["bbox"] != box:
                reason = "changed_target_needs_infrared_evidence"
            return _result(
                chosen,
                "SWITCH" if chosen != box else "KEEP",
                reason,
                evidence=review,
                boundary_referral=referral,
            )
        except Exception as exc:
            return _result(box, "KEEP", str(exc), "failed")
        finally:
            reviewer.session.close()

    def camera_distance(self, key, row, incoming_bbox):
        args = self._args("camera_distance", key, row)
        box = _box(incoming_bbox)
        if not camera_scope(row["query"]):
            return _result(box, "KEEP", "outside_camera_whole_object_scope")
        rgb, display, raw, legend = self._depth(row)
        if raw is None:
            return _result(box, "KEEP", "no_native_camera_depth")
        reviewer = depth_client.Client(args, key, legend)
        spec = {**classify(row["query"]), "query": row["query"], "key": key, "mainline_bbox": box}
        try:
            first = camera_roster.gather(reviewer, spec, rgb, display, raw)
            origin = first["evidence"]
            registry = origin.get("registry", {})
            if len(registry) < 2:
                return _result(box, "KEEP", first.get("reason", "no_registered_pair"), evidence=origin)
            spec.update(v2_registry=registry, v2_incumbent_id=origin["incumbent_id"])
            final = camera_review.run_review(reviewer, spec, rgb, display, raw)
            return _result(
                final["bbox"],
                final["action"],
                final["reason"],
                evidence=final["evidence"],
                registration=origin,
            )
        except Exception as exc:
            return _result(box, "KEEP", str(exc), "failed")
        finally:
            reviewer.session.close()
