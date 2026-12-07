from __future__ import annotations
import argparse
import base64
import concurrent.futures
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import types
import urllib.error
import urllib.request
import zipfile
import zlib
HERE = Path(__file__).resolve().parent
ENTRY_VERSION = 'fixed_8578_prediction_patch_no_reference_gate_v2'
CORE_SOURCE = (Path(__file__).parent / 'support_selection.py').read_text(encoding='utf8')

ZIP_DATE = (2026, 10, 28, 0, 0, 0)
VERIFY_PROMPT = '''TARGET QUERY: "{query}"

The RED box is the current answer. Judge carefully:
- If it covers the correct object/instance and all its visible parts, answer correct.
- Otherwise answer wrong and give the box of the correct ENTIRE target.
Return only one JSON object:
{{"verdict": "correct"}}
or
{{"verdict": "wrong", "bbox_2d": [x1, y1, x2, y2]}}
Box normalized 0-1000 on this image. If the target is not visible: {{"verdict": "wrong", "absent": true}}.
'''


def _load_core():
    module = types.ModuleType('_fixed8578_patch_core')
    exec(compile(CORE_SOURCE, '<embedded_patch_algorithm>', 'exec'), module.__dict__)
    return module
CORE = _load_core()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def signature(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_submission(path):
    path = Path(path)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as stream:
            names = [n for n in stream.namelist() if n.lower().endswith('.json') and not n.startswith('__MACOSX/')]
            if len(names) != 1:
                raise ValueError('Submission ZIP must contain exactly one JSON file')
            raw = stream.read(names[0])
        return json.loads(raw.decode('utf-8-sig'))
    return json.loads(path.read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def write_bundle(document, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    temporary = directory/'submission.json.tmp'
    temporary.write_bytes(raw)
    os.replace(temporary, directory/'submission.json')
    info = zipfile.ZipInfo('submission.json', date_time=ZIP_DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    temporary_zip = directory/'submission.zip.tmp'
    with zipfile.ZipFile(temporary_zip, 'w') as stream:
        stream.writestr(info, raw)
    os.replace(temporary_zip, directory/'submission.zip')
    return {'json_sha256': hashlib.sha256(raw).hexdigest(),
            'zip_sha256': hashlib.sha256((directory/'submission.zip').read_bytes()).hexdigest(),
            'json': str((directory/'submission.json').resolve()), 'zip': str((directory/'submission.zip').resolve())}


def parse_verification_response(content):
    """Single full image, declared 0-1000 only: never infer pixel/crop coordinates."""
    text = (content or '').strip()
    if text.startswith('```'):
        text = '\n'.join(text.splitlines()[1:-1]).strip()
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return {'status': 'failed', 'reason': 'invalid_json'}
    if not isinstance(data, dict) or data.get('verdict') not in ('correct', 'wrong'):
        return {'status': 'failed', 'reason': 'invalid_verdict'}
    if data['verdict'] == 'correct':
        return {'status': 'success', 'verdict': 'correct'}
    if data.get('absent') is True:
        return {'status': 'success', 'verdict': 'wrong', 'absent': True}
    box = data.get('bbox_2d')
    if not isinstance(box, list) or len(box) != 4:
        return {'status': 'failed', 'reason': 'no_valid_box'}
    try:
        if any(isinstance(v, bool) for v in box):
            raise ValueError('bool coordinate')
        normalized = [float(v)/1000 for v in box]
    except (ValueError, TypeError, OverflowError):
        return {'status': 'failed', 'reason': 'invalid_coordinate'}
    # Normalized fractions are not silently interpreted as 0-1000 values.
    if max(abs(v) for v in normalized) <= .001 and any(v != 0 for v in normalized):
        return {'status': 'failed', 'reason': 'wrong_coordinate_scale'}
    if not CORE.valid_box(normalized):
        return {'status': 'failed', 'reason': 'invalid_geometry'}
    return {'status': 'success', 'verdict': 'wrong', 'bbox': [round(v, 6) for v in normalized]}


def request_signature(key, baseline, query, model, image_sha256=None):
    return signature({'version': ENTRY_VERSION, 'key': key, 'baseline': CORE.baseline_signature(baseline),
                      'item': query, 'model': model, 'prompt': VERIFY_PROMPT,
                      'image_sha256': image_sha256, 'thinking': False, 'max_tokens': 512,
                      'coordinate_space': 'full_image_0_1000'})


def resolve_image(image_root, relative):
    path = Path(relative)
    if path.is_absolute() and path.is_file():
        return path
    root = Path(image_root)
    choices = [root/path, root/'Images'/path]
    if relative.replace('\\', '/').startswith('Images/'):
        choices.append(root/Path(relative.replace('\\', '/')[7:]))
    for item in choices:
        if item.is_file():
            return item
    raise FileNotFoundError('Visible image not found: ' + relative)


def run_verification_api(args, payload, baseline, allowed_keys):
    """Optional explicit refresh. Saved run is never modified; failures KEEP."""
    from PIL import Image, ImageDraw
    if args.image_root is None:
        raise ValueError('--image-root is required for verification API calls')
    checkpoint_path = args.output_dir/'verification_checkpoint.json'
    records = {}
    if checkpoint_path.exists():
        checkpoint = read_submission(checkpoint_path)
        records = checkpoint.get('records', {})
    lock = threading.RLock()
    calls = 0
    queries = payload['inference']['queries']
    def work(key):
        nonlocal calls
        query = queries[key]
        try:
            path = resolve_image(args.image_root, query['visible'])
            image_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            digest = request_signature(key, baseline, query, args.model, image_digest)
            previous = records.get(key, {})
            if args.verification == 'api-resume' and previous.get('signature') == digest and previous.get('status') in ('success', 'failed'):
                if previous.get('status') == 'success' or not args.retry_failed:
                    return key, previous
            with Image.open(path) as source:
                image = source.convert('RGB')
            w, h = image.size
            box = baseline[key]['bbox']
            ImageDraw.Draw(image).rectangle([box[0]*w,box[1]*h,box[2]*w,box[3]*h],
                                           outline=(255,0,0),width=max(3,round(min(w,h)/200)))
            buffer = io.BytesIO()
            image.save(buffer, format='PNG')
            encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
            body = {'model': args.model, 'messages': [{'role': 'user', 'content': [
                {'type':'image_url','image_url':{'url':'data:image/png;base64,'+encoded}},
                {'type':'text','text':VERIFY_PROMPT.format(query=query['query'])}]}],
                'max_tokens':512,'temperature':0.0,'chat_template_kwargs':{'enable_thinking':False}}
            token = os.environ.get(args.api_key_env, 'EMPTY')
            request = urllib.request.Request(args.api_base.rstrip('/')+'/chat/completions',
                data=json.dumps(body).encode('utf-8'),headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
            started = time.monotonic()
            with lock:
                calls += 1
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                result = json.load(response)
            content = result['choices'][0]['message'].get('content') or ''
            row = parse_verification_response(content)
            row.update(key=key,signature=digest,raw_content=content[:4000],usage=result.get('usage'),
                       seconds=round(time.monotonic()-started,3), image_sha256=image_digest)
        except Exception as error:
            row = {'key':key,'status':'failed','reason':type(error).__name__+': '+str(error)[:220]}
            if 'digest' in locals():
                row['signature'] = digest
        with lock:
            records[key] = row
            atomic_json(checkpoint_path, {'version':ENTRY_VERSION,'records':records})
        return key, row
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(work, k) for k in allowed_keys]
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            key, row = future.result()
            if n<=10 or n%25==0 or n==len(futures):
                print(f'  verify {n}/{len(futures)} {key} {row.get("status")} {row.get("verdict", "")}',flush=True)
    return records, calls

