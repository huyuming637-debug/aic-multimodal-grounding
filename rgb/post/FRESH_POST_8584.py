"""Refine selected small-object boundaries and resolve eligible ordinal detections on CPU."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
VERSION = 'fresh_post8584_frozen_cpu_and_detector_v2'
ADAPTER_SHA256 = '83929ce05c663b89dd962da954f1cb9bd7a69bff032ebb9c1da7f86bd8b4208f'
ORIGINAL_DETECTOR_MODEL_SHA256 = '6d6adf93778387e01b331ae5d9a61dc70d25c673e3deec58419d0f51cd97a966'


def _get(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _filehash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    os.replace(temp, path)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _frozen():
    # Import defines RULES/ORDER and text of CONTRAST; load_payload is NOT called.
    return _load(HERE / 'upstream/PATCH_POST_8584.py', '_live_post8584_frozen_algorithms')


def needs_detector(queries, routes=None):
    """Conservative early check before the fresh candidate pools exist.

    This only tests the unchanged strict plain-category ordinal grammar. The
    later stage still applies its candidate-disagreement trigger, so this may
    overestimate work but cannot silently miss an eligible detector dependency.
    """
    frozen = _frozen()
    for key, query in queries.items():
        route = (routes or {}).get(key, 'ordinary')
        if isinstance(route, dict):
            route = route.get('route', 'ordinary')
        order, _ = frozen.ORDER.parse_order(query.get('query', ''), route)
        if order and not order['modifiers'] and order['target_noun'] == order['category']:
            return True
    return False


def _detector_model(config):
    model_path = (_get(config, 'dino_model_path') or _get(config, 'detector_model_path')
                  or os.environ.get('AIC_DINO_MODEL_PATH'))
    if not model_path:
        raise ValueError('This original 8587 stage needs local Grounding-DINO weights. Set '
                         '--dino-model-path (or config.detector_model_path / AIC_DINO_MODEL_PATH). '
                         'Its inventory cannot be replaced with a historical fixed-query cache in a fresh run.')
    adapter_path = HERE / 'DETECT_INSTANCES_CPU.py'
    if not adapter_path.is_file() or _filehash(adapter_path) != ADAPTER_SHA256:
        raise ValueError('The original frozen DETECT_INSTANCES_CPU.py adapter is missing or changed')
    adapter = _load(adapter_path, '_live_post8584_detector_manifest')
    model_config_path = Path(model_path) / 'config.json'
    if not model_config_path.is_file():
        raise ValueError('Grounding-DINO config.json is missing: ' + str(model_config_path))
    model_config = json.loads(model_config_path.read_text(encoding='utf-8-sig'))
    if model_config.get('model_type') != 'grounding-dino':
        raise ValueError('The detector path must be Grounding-DINO, not the Qwen model directory')
    manifest = adapter.model_manifest(Path(model_path))
    model_sha = adapter.digest(manifest)
    if model_sha != ORIGINAL_DETECTOR_MODEL_SHA256 and not bool(_get(config, 'detector_allow_different_model', False)):
        raise ValueError('Grounding-DINO files do not match the original 8587 detector manifest. '
                         'Use the original local weights; an alternative detector is a new experimental variant.')
    return Path(model_path).resolve(), adapter_path, model_sha


def preflight(config, needed=True):
    """Check dependencies before starting the long Qwen pipeline.

    No model is loaded, no inference request is sent, and no old predictions are
    read. ``needed`` means a DINO-dependent ordinal can occur; NumPy/SciPy/Pillow
    are checked in the calling interpreter for the CPU contrast stage either way.
    """
    missing = [name for name in ('numpy', 'scipy', 'PIL') if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Fresh post8584 client dependencies are missing: ' + ', '.join(missing)
                           + '. Install numpy scipy Pillow in the client interpreter before Qwen prediction.')
    image_root = _get(config, 'image_root')
    if not image_root or not Path(image_root).is_dir():
        raise ValueError('The fresh post8584 image_root directory does not exist')
    result = {'ready': True, 'detector_needed': bool(needed), 'client_python': sys.executable,
              'cpu_dependencies': ['numpy', 'scipy', 'Pillow'], 'learned_model_calls': 0,
              'weights_loaded': False, 'reference_loaded': False}
    if not needed:
        return result
    model_path, adapter_path, model_sha = _detector_model(config)
    interpreter = str(_get(config, 'detector_python') or sys.executable)
    probe = (
        'import json,sys; import PIL,torch,transformers; '
        'from transformers import AutoConfig,AutoProcessor,AutoModelForZeroShotObjectDetection; '
        'print("AIC_DETECTOR_PREFLIGHT="+json.dumps({"python":sys.executable,"torch":torch.__version__,'
        '"transformers":transformers.__version__,"Pillow":PIL.__version__,"device":"cpu"}))'
    )
    try:
        completed = subprocess.run([interpreter, '-c', probe], capture_output=True, text=True,
                                   encoding='utf8', errors='replace', timeout=90, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError('The independent CPU detector interpreter cannot pass its import preflight: '
                           + interpreter + '; ' + str(exc)) from exc
    versions = None
    for line in completed.stdout.splitlines():
        if line.startswith('AIC_DETECTOR_PREFLIGHT='):
            versions = json.loads(line.split('=', 1)[1])
    if completed.returncode or versions is None:
        raise RuntimeError('The independent CPU detector environment is missing/incompatible. Interpreter: '
                           + interpreter + '. Import error: ' + (completed.stderr or completed.stdout)[-4000:])
    result.update(detector_python=interpreter, detector_versions=versions,
                  detector_model_path=str(model_path), detector_model_manifest_sha256=model_sha,
                  original_detector_model=model_sha == ORIGINAL_DETECTOR_MODEL_SHA256,
                  detector_adapter_sha256=_filehash(adapter_path))
    return result


def _image_path(root, relative):
    root = Path(root).resolve()
    relative = str(relative).replace('\\', '/')
    if Path(relative).is_absolute() or ':' in relative.split('/')[0]:
        raise ValueError('Image paths must be relative to --image-root')
    options = [root / relative]
    if relative.startswith('Images/') and root.name.lower() == 'images':
        options.append(root / relative[len('Images/'):])
    for option in options:
        path = option.resolve()
        if not path.is_relative_to(root):
            raise ValueError('Image path escapes --image-root')
        if path.is_file():
            return path
    raise FileNotFoundError('Image not found: ' + relative)


def _build_payload(baseline, inference, image_root, frozen):
    from PIL import Image
    queries = inference.get('queries')
    routes = inference.get('routes')
    candidates = inference.get('candidate_pools', inference.get('candidates'))
    if not isinstance(queries, dict) or set(queries) != set(baseline):
        raise ValueError('Fresh post stage requires the matching queries and baseline')
    if not isinstance(routes, dict) or set(routes) != set(queries):
        raise ValueError('Fresh post stage requires a route for every input query')
    if not isinstance(candidates, dict):
        raise ValueError('Fresh post stage requires this run\'s candidate pools')
    sizes = {}
    for key, query in queries.items():
        if not frozen.RULES.valid(baseline[key].get('bbox')):
            raise ValueError('Invalid fresh baseline bbox: ' + key)
        if any(baseline[key].get(f, '') != query.get(f, '') for f in ('visible', 'infrared', 'depth', 'query')):
            raise ValueError('Fresh baseline/query identity mismatch: ' + key)
        rel = query['visible']
        if rel not in sizes:
            path = _image_path(image_root, rel)
            with Image.open(path) as im:
                sizes[rel] = list(im.size)
    return {'queries': queries, 'routes': routes, 'candidates': candidates,
            'image_sizes': sizes}


def _cpu_observations(keys, payload, baseline, out, image_root, frozen):
    from PIL import Image
    algorithm = hashlib.sha256(frozen.CONTRAST_SOURCE.encode()).hexdigest()
    if not keys:
        return {}, {'selected': 0, 'new_cpu_observations': 0,
                    'resumed_cpu_observations': 0, 'algorithm_sha256': algorithm}
    try:
        contrast = frozen.module(frozen.CONTRAST_SOURCE, '_live_post8584_local_contrast')
    except ImportError as exc:
        raise RuntimeError('The original CPU contrast stage requires numpy, scipy and Pillow in the client environment; no model service was changed.') from exc
    checkpoint = out / 'cpu_observations.json'
    state = json.loads(checkpoint.read_text(encoding='utf8')) if checkpoint.exists() else {'records': {}}
    if not isinstance(state.get('records'), dict):
        raise ValueError('Malformed fresh CPU checkpoint')
    observations, generated, reused = {}, 0, 0
    for key in keys:
        relative = payload['queries'][key]['visible']
        path = _image_path(image_root, relative)
        image_sha = _filehash(path)
        signature = _digest({'algorithm_sha256': algorithm, 'image_sha256': image_sha,
                             'baseline_bbox': baseline[key]['bbox'], 'native_size': payload['image_sizes'][relative]})
        cached = state['records'].get(signature)
        if (cached is not None and cached.get('signature') == signature
                and cached.get('status') in ('proposal', 'abstain')):
            result = copy.deepcopy(cached)
            reused += 1
        else:
            with Image.open(path) as image:
                result = {'signature': signature, 'baseline_bbox': list(baseline[key]['bbox']),
                          'source_image_sha256': image_sha, 'native_size': list(image.size),
                          **contrast.proposal(image, baseline[key]['bbox'])}
            state['records'][signature] = result
            _atomic(checkpoint, state)
            generated += 1
        observations[key] = {**result, 'key': key}
    return observations, {'selected': len(keys), 'new_cpu_observations': generated,
                          'resumed_cpu_observations': reused, 'algorithm_sha256': algorithm}


def _linecount(path):
    if not path.is_file():
        return 0
    with path.open('r', encoding='utf8') as f:
        return sum(bool(line.strip()) for line in f)


def _detector_inventories(keys, orders, payload, out, image_root, config):
    if not keys:
        return {}, {'selected': 0, 'new_detector_calls': 0, 'reason': 'no_eligible_ordinal_risk_queries'}
    model_path, adapter_path, model_sha = _detector_model(config)
    detector_out = out / 'detector'
    detector_out.mkdir(parents=True, exist_ok=True)
    plan = detector_out / 'plan.json'
    # No baseline or full referring expression is sent to the independent detector.
    _atomic(plan, {'version': VERSION, 'items': {key: {'visible': payload['queries'][key]['visible'],
                                                     'category': orders[key]['category']} for key in keys}})
    interpreter = _get(config, 'detector_python') or sys.executable
    command = [str(interpreter), str(adapter_path), '--plan', str(plan),
               '--image-root', str(Path(image_root).resolve()), '--model-path', str(Path(model_path).resolve()),
               '--output-dir', str(detector_out), '--device', 'cpu']
    # Successful/empty detections resume, while failed records are transient work
    # by default. The caller can explicitly keep failures only for diagnostics.
    retry_failed = bool(_get(config, 'retry_failed', True))
    if retry_failed:
        command.append('--retry-failed')
    before = _linecount(detector_out / 'detector_ledger.jsonl')
    with (detector_out / 'detector_run.log').open('a', encoding='utf8') as log:
        log.write('\n[original adapter; independent image/category inputs]\n')
        log.flush()
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError('Fresh Grounding-DINO inventory failed (exit %s). Details: %s. '
                           'Existing CPU observations/checkpoints were preserved.' %
                           (result.returncode, detector_out / 'detector_run.log'))
    record_path = detector_out / 'inventories.json'
    if not record_path.is_file():
        raise RuntimeError('Grounding-DINO returned without an inventory')
    data = json.loads(record_path.read_text(encoding='utf-8-sig'))
    inventories = data.get('inventories', {})
    if set(inventories) != set(keys):
        raise RuntimeError('Fresh detector inventory does not cover the selected query set')
    for key, inv in inventories.items():
        if inv.get('visible') != payload['queries'][key]['visible'] or inv.get('category') != orders[key]['category']:
            raise ValueError('Fresh detector image/category mismatch: ' + key)
        if inv.get('status') in ('success', 'empty'):
            actual_sha = _filehash(_image_path(image_root, payload['queries'][key]['visible']))
            if inv.get('image_sha256') != actual_sha:
                raise ValueError('Detector inventory has stale image content: ' + key)
    return inventories, {'selected': len(keys), 'new_detector_calls':
                          _linecount(detector_out / 'detector_ledger.jsonl') - before,
                          'meta': data.get('meta'), 'model_manifest_sha256': model_sha,
                          'same_original_detector_model': model_sha == ORIGINAL_DETECTOR_MODEL_SHA256,
                          'retry_failed': retry_failed,
                          'inventory_file': str(record_path),
                          'failed_or_pending': [k for k, r in inventories.items() if r.get('status') not in ('success', 'empty')]}


def run_stage(baseline, inference, output_dir, config):
    """Return (predictions, audit) using only fresh inputs or matching new caches.

    config: image_root; dino_model_path / detector_model_path when ordinal
    candidates trigger; optional detector_python and retry_failed.
    """
    start = time.monotonic()
    image_root = _get(config, 'image_root')
    if not image_root:
        raise ValueError('image_root is required for the fresh post-8584 stage')
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = _frozen()
    payload = _build_payload(baseline, inference, image_root, frozen)
    cpu_keys, ordinal_keys, orders = frozen.selectors(payload, baseline)
    environment = preflight(config, needed=bool(ordinal_keys))
    cpu, cpu_detail = _cpu_observations(cpu_keys, payload, baseline, out, image_root, frozen)
    inventories, detector_detail = _detector_inventories(ordinal_keys, orders, payload, out, image_root, config)
    proposals, cpu_audit, ordinal_audit = {}, [], []
    for key, obs in cpu.items():
        box = obs.get('bbox') if obs['status'] == 'proposal' else None
        if box is not None and not frozen.RULES.valid(box):
            raise ValueError('Invalid CPU proposal: ' + key)
        cpu_audit.append({'key': key, 'baseline_bbox': baseline[key]['bbox'], 'proposal_bbox': box,
                          'status': obs['status'], 'reason': obs['reason'],
                          'source_image_sha256': obs['source_image_sha256'], 'signature': obs['signature']})
        if box is not None:
            proposals.setdefault(key, {})['cpu_contrast'] = box
    for key in ordinal_keys:
        inv = inventories.get(key)
        box, reason = frozen.inventory_rank(inv, orders[key])
        ordinal_audit.append({'key': key, 'baseline_bbox': baseline[key]['bbox'], 'proposal_bbox': box,
                              'reason': reason, 'order': orders[key],
                              'source_image_sha256': inv.get('image_sha256') if inv else None,
                              'inventory_signature': inv.get('signature') if inv else None})
        if box is not None:
            proposals.setdefault(key, {})['detector_geometry'] = box
    predictions, changes, conflicts = copy.deepcopy(baseline), [], []
    for key, methods in sorted(proposals.items()):
        boxes = list(methods.values())
        if len(boxes) > 1 and any(b != boxes[0] for b in boxes[1:]):
            conflicts.append({'key': key, 'proposals': methods, 'action': 'keep_baseline'})
            continue
        if boxes[0] != baseline[key]['bbox']:
            predictions[key]['bbox'] = boxes[0]
            changes.append({'key': key, 'methods': list(methods), 'before': baseline[key]['bbox'], 'after': boxes[0]})
    for key in baseline:
        if not frozen.RULES.valid(predictions[key]['bbox']):
            raise AssertionError('Invalid post8584 output: ' + key)
        if {k: v for k, v in predictions[key].items() if k != 'bbox'} != {k: v for k, v in baseline[key].items() if k != 'bbox'}:
            raise AssertionError('Non-bbox field changed: ' + key)
    failed = detector_detail.get('failed_or_pending', [])
    audit = {'version': VERSION, 'complete': not failed, 'queries': len(predictions),
             'baseline_sha256_canonical': _digest(baseline), 'inference_sha256_canonical': _digest(inference),
             'prediction_sha256_canonical': _digest(predictions), 'fresh_from_images': True,
             'historical_payload_loaded': False, 'reference_loaded': False, 'qwen_model_calls': 0,
             'new_detector_model_calls': detector_detail['new_detector_calls'],
             'frozen_postprocessor_sha256': _filehash(HERE / 'upstream/PATCH_POST_8584.py'),
             'cpu_selected': len(cpu_keys), 'ordinal_risk_selected': len(ordinal_keys),
             'cpu_detail': cpu_detail, 'detector_detail': detector_detail,
             'preflight': environment, 'incomplete_keys': list(failed),
             'incomplete_action': 'retain_baseline_for_failed_keys_and_resume_stage_before_final_adoption' if failed else None,
             'cpu_audit': cpu_audit, 'ordinal_audit': ordinal_audit,
             'changes': changes, 'changed': len(changes), 'proposal_conflicts': conflicts,
             'seconds': round(time.monotonic() - start, 3),
             'historical_official_score': None,
             'note': 'Fresh execution of original rules. Different model/runtime outputs may differ from historical8587/8600; no official score is implied.'}
    _atomic(out / 'submission.json', predictions)
    _atomic(out / '00_POST_8584_FRESH_AUDIT.json', audit)
    return predictions, audit
