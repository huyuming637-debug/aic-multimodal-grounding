"""Build the two training datasets from the independent RGB grounding annotations."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from annotations import make_messages, read_jsonl, validate_rows, video_split
from examples import ab_records, direct_records, rng, scene_records
from prompts import _ab_zoom_from_marked, ab_pair_verifier_prompt, draw_numbered_candidates


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing output differs at {path}. Use another directory.")
        return
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(content)
    temporary.replace(path)


def write_jsonl(path, rows):
    content = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"),
                                 allow_nan=False) + "\n" for row in rows)
    write_once(path, content.encode("utf-8"))


def mixed_examples(train, image_root, out):
    by_image = defaultdict(list)
    by_id = {}
    for row in train:
        by_image[row["relative_image"]].append(row)
        by_id[row["id"]] = row
    direct = direct_records(train, 4418, image_root, "train_direct")
    scene = scene_records(train, by_image, 2008, image_root, "train_scene")
    pairs, recipes = ab_records(train, by_image, 1606, image_root, out, "train_ab")
    original = direct + scene + pairs
    rng("full", "shuffle").shuffle(original)
    kept = [r for r in original if r["task"] != "ab"]
    used_direct = {r["_meta"]["target_id"] for r in direct}
    extra = direct_records([r for r in train if r["id"] not in used_direct],
                           1206, image_root, "lowab_extra_direct_v1")

    # Both label orders of a physical pair are retained in the same task variant.
    selected = pairs[:400]
    for i, row in enumerate(selected):
        if i // 2 % 2 == 0:
            continue
        target = by_id[row["_meta"]["target_id"]]
        siblings = [(r["id"], r["query"]) for r in by_image[target["relative_image"]]
                    if r["id"] != target["id"]]
        prompt = ab_pair_verifier_prompt(target["query"], siblings, variant="crosscheck")
        row["messages"][0]["content"] = "<image>\n<image>\n" + prompt
        row["images"].reverse()
    result = kept + extra + selected
    rng("lowab_full_shuffle_v1").shuffle(result)
    expected = {"direct_a": 2812, "direct_d": 2812, "scene": 2008, "ab": 400}
    if Counter(r["task"] for r in result) != expected:
        raise ValueError("Invalid multi-task mix")
    return [{"messages": r["messages"], "images": r["images"]} for r in result], recipes[:400]


def render(recipes, image_root, out):
    for recipe in recipes:
        source = image_root / recipe["relative_image"]
        with Image.open(source) as image:
            if image.size != (recipe["width"], recipe["height"]):
                raise ValueError(f"Dimensions changed: {source}")
            marked = draw_numbered_candidates(image.convert("RGB"), recipe["boxes"],
                                              recipe["label_to_idx"])
        zoom = _ab_zoom_from_marked(marked, recipe["boxes"])
        for view, role in ((marked, "full"), (zoom, "zoom")):
            content = BytesIO()
            view.save(content, format="JPEG", quality=95)
            write_once(out / recipe[f"{role}_relative_path"], content.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.image_root.resolve()
    out = args.out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Prepare the training dataset outside the source images")
    rows, images, _ = validate_rows(read_jsonl(args.annotations))
    for relative, (width, height, _) in images.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Image outside source directory: {relative}")
        with Image.open(path) as image:
            if image.size != (width, height):
                raise ValueError(f"Annotation and image dimensions differ: {relative}")
    video_split(rows)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    mixed, recipes = mixed_examples(train, root.as_posix(), out.as_posix())
    render(recipes, root, out)
    write_jsonl(out / "direct_train.jsonl", [make_messages(r, root.as_posix()) for r in train])
    write_jsonl(out / "direct_val.jsonl", [make_messages(r, root.as_posix()) for r in val])
    write_jsonl(out / "full_train.jsonl", mixed)
    print(json.dumps({"direct": len(train), "val": len(val), "full": len(mixed),
                      "ab_view_pairs": len(recipes)}))


if __name__ == "__main__":
    main()
