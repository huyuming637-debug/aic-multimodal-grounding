import json
import time

from . import client as runner


def system_prompt(legend):
    return (
        "Ground the supplied English expression in this scene. Image 1 is clean RGB; "
        "image 2 is the accompanying depth source for this scene. "
        + legend
        + " Output one JSON object only. Return all spatial coordinates in original-view integers 0..1000."
    )


class Client(runner.Model):
    def __init__(self, args, key, legend):
        super().__init__(args, key)
        self.system = system_prompt(legend)

    def ask(self, stage, prompt, images, validate):
        image_payload = [runner.encoded_image(im) for im in images]
        limit = 3900 if stage.startswith("propose") else 750
        error = ""
        for attempt in range(1, self.args.retries + 2):
            self.seq += 1
            text = (
                prompt
                if attempt == 1
                else prompt
                + "\nYour last response was unusable: "
                + error[:180]
                + ". Return a complete JSON object following the schema."
            )
            payload = {
                "model": self.args.model,
                "temperature": 0,
                "max_tokens": limit,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": self.system},
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": text}, *[p for p, _ in image_payload]],
                    },
                ],
            }
            rec = dict(
                key=self.key,
                stage=stage,
                attempt=attempt,
                system=self.system,
                prompt=text,
                model=self.args.model,
                images=[v for _, v in image_payload],
                max_tokens=limit,
            )
            started = time.monotonic()
            trace = self.path / f"{self.run_id}_{self.seq:03d}_{stage}.json"
            try:
                response = self.session.post(
                    self.args.api_base.rstrip("/") + "/chat/completions",
                    json=payload,
                    timeout=(10, self.args.timeout),
                )
                rec["http_status"] = response.status_code
                if not response.ok:
                    rec["error_body"] = response.text[:4000]
                response.raise_for_status()
                body = response.json()
                rec["raw_response"] = body
                choice = body["choices"][0]
                rec.update(usage=body.get("usage"), finish_reason=choice.get("finish_reason"))
                value = json.loads(choice["message"]["content"])
                if (
                    choice.get("finish_reason") == "length"
                    or not isinstance(value, dict)
                    or not validate(value)
                ):
                    raise ValueError("Truncated output, invalid fields, or unavailable action/ID")
                self.last_trace = trace
                return value
            except Exception as exc:
                error = str(exc)
                rec["error"] = error[:600]
                if attempt > self.args.retries:
                    raise
            finally:
                rec["seconds"] = round(time.monotonic() - started, 3)
                runner.save(trace, rec)
