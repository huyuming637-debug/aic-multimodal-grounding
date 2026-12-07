from routing.target import rule_classify


def route(row):
    original = row["mainline_bbox"]
    review = row["v1"]
    proposal = review.get("proposal") or {}
    evidence = review.get("evidence") or {}
    verdict = evidence.get("independent_verdict") or {}
    incumbent, rival = evidence.get("incumbent_id"), evidence.get("alternative_id")
    initial_extent = proposal.get("action") == "SUSPECT" and proposal.get("kind") == "extent"
    verified_extent = (
        rival is not None
        and incumbent is not None
        and verdict.get("reference_verified") is True
        and verdict.get("choice") == rival
        and verdict.get(incumbent) == "extent"
        and verdict.get(rival) == "none"
    )
    referral = None
    if initial_extent or verified_extent:
        box = (evidence.get("registered_boxes") or {}).get(rival) or proposal.get("rival_box")
        if box is not None and not (
            len(box) == 4
            and all(type(v) is int for v in box)
            and 0 <= box[0] < box[2] <= 1000
            and 0 <= box[1] < box[3] <= 1000
        ):
            raise ValueError("Invalid registered rival: " + row["key"])
        referral = dict(
            key=row["key"],
            query=row["query"],
            visible=row["visible"],
            depth=row["depth"],
            original_box=original,
            candidate_box=[x / 1000 for x in box] if box else None,
            source="initial_extent" if initial_extent else "verified_extent",
            hypothesis=proposal.get("hypothesis"),
            observation=verdict.get("observation"),
            reason=review["reason"],
            evidence=evidence,
        )
        if rule_classify(row["query"])["needs_ir"]:
            referral["requires_ir_verification"] = True
        return original, referral
    if review["action"] == "SWITCH":
        if (
            proposal.get("kind") not in ("identity", "distance")
            or (evidence.get("corroboration") or {}).get("verdict") != "CONFIRMED"
        ):
            raise ValueError("Unconfirmed object switch: " + row["key"])
        # An RGB/depth review cannot confirm a different object's thermal signature.
        if rule_classify(row["query"])["needs_ir"]:
            return original, None
        return review["bbox"], None
    if review["action"] != "KEEP" or review["bbox"] != original:
        raise ValueError("Inconsistent keep: " + row["key"])
    return original, None
