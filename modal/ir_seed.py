SYSTEM = "You locate the object referred to by a text expression in an image. Return JSON only."


def prompt_for(query):
    return (
        f"Expression: {query}\nImage 1 is RGB and image 2 is infrared. Use RGB to identify objects, "
        "infrared for thermal evidence. Distinguish the complete entity, its named part and a thermal "
        "region as requested. Place the final answer on image 1. Use original RGB XYXY integer coordinates, "
        'each from 0 through 1000. Return {"bbox":[x1,y1,x2,y2]}.'
    )


def valid_answer(value):
    b = value.get("bbox") if isinstance(value, dict) else None
    return (
        isinstance(b, list)
        and len(b) == 4
        and all(type(v) is int and 0 <= v <= 1000 for v in b)
        and b[0] < b[2]
        and b[1] < b[3]
    )


def locate_pair(model, query, rgb, infrared):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A target expression is required.")
    answer = model.ask("direct", SYSTEM, prompt_for(query), [rgb, infrared], valid_answer)
    if not valid_answer(answer):
        raise ValueError("Dual-image locator returned an invalid RGB bbox.")
    box = answer["bbox"]
    return {
        "status": "success",
        "bbox": [n / 1000 for n in box],
        "candidates_1000": {"C1": box},
        "labels": {"C1": "dual-image target"},
        "tool": "locate_pair",
    }
