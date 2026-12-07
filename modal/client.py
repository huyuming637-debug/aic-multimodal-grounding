import base64
import hashlib
import io
import json
import os
import time
from uuid import uuid4

import requests
from PIL import Image


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def valid_box(b):
    return (
        isinstance(b, list)
        and len(b) == 4
        and all(type(n) is int and 0 <= n <= 1000 for n in b)
        and b[0] < b[2]
        and b[1] < b[3]
    )


def norm(b):
    return [v / 1000 for v in b]


def read_input(root, path):
    p = (root / path).resolve()
    p.relative_to(root)
    raw = p.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB"), digest(raw)


def encoded_image(im):
    # Original size, lossless PNG. Any model-side processor limit is controlled by the bound service.
    stream = io.BytesIO()
    im.save(stream, format="PNG", compress_level=1)
    raw = stream.getvalue()
    return (
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode("ascii")},
        },
        {"size": list(im.size), "png_sha256": digest(raw)},
    )


class Model:
    def __init__(self, args, key):
        self.args = args
        self.key = key
        self.path = args.out / "traces" / key
        self.run_id = uuid4().hex[:12]
        self.seq = 0
        self.session = requests.Session()

    def ask(self, stage, system, prompt, images, validate):
        if not 1 <= len(images) <= 4:
            raise ValueError(f"unsupported image count: {len(images)}")
        attached = [encoded_image(img) for img in images]
        last_error = ""
        for attempt in range(self.args.retries + 1):
            self.seq += 1
            stamp = self.path / f"{self.run_id}_{self.seq:03d}_{stage}.json"
            sent = (
                prompt
                if attempt == 0
                else prompt
                + "\nPrevious response could not be used. "
                + last_error
                + ". Follow the specified JSON fields, IDs and integer coordinates."
            )
            rec = {
                "key": self.key,
                "stage": stage,
                "attempt": attempt + 1,
                "system": system,
                "prompt": sent,
                "images": [ev for _, ev in attached],
                "model": self.args.model,
            }
            payload = {
                "model": self.args.model,
                "temperature": 0,
                "max_tokens": 700,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": sent}, *[image for image, _ in attached]],
                    },
                ],
            }
            start = time.monotonic()
            try:
                resp = self.session.post(
                    self.args.api_base.rstrip("/") + "/chat/completions",
                    json=payload,
                    timeout=(10, self.args.timeout),
                )
                rec["http_status"] = resp.status_code
                if not resp.ok:
                    rec["error_body"] = resp.text[:4000]
                resp.raise_for_status()
                body = resp.json()
                choice = body["choices"][0]
                rec.update(
                    raw_response=body, usage=body.get("usage"), finish_reason=choice.get("finish_reason")
                )
                obj = json.loads(choice["message"]["content"])
                if not isinstance(obj, dict) or not validate(obj):
                    raise ValueError("invalid fields, box or candidate ID")
                return obj
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
                last_error = str(exc)[:400]
                rec["error"] = last_error
                if attempt >= self.args.retries:
                    raise
            finally:
                rec["seconds"] = round(time.monotonic() - start, 3)
                save(stamp, rec)
