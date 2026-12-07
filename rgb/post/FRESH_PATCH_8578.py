"""Select supported whole-object expansions, then verify competing proposals on the current image."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
VERSION = 'fresh_original_b_se_verification_v1'
SE_REQUIRED = frozenset(('r1_union', 'r1_full', 'comp_scale05', 'r2_box',
    'comp_direct', 'r2_direct', 'r4_direct', 'r2_box2', 'comp_scale15'))


def _get(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def _load_se():
    name = '_fresh_se_generation_provider'
    spec = importlib.util.spec_from_file_location(name, HERE/'FRESH_SE_GENERATION.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_legacy(config):
    path = Path(_get(config, 'patch8578_source', HERE/'upstream/PATCH_8578.py'))
    name = '_fresh_original_patch8578_' + filehash(path)[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module, path


def _validate_inputs(core, baseline, inference):
    core.validate_baseline(baseline)
    for name in ('queries', 'routes', 'candidate_pools'):
        if not isinstance(inference.get(name), dict):
            raise ValueError('Missing new-run inference mapping: ' + name)
    if set(inference['queries']) != set(baseline):
        raise ValueError('New-run queries and baseline key sets differ')
    for key, item in inference['queries'].items():
        if any(item.get(f, '') != baseline[key].get(f, '')
               for f in ('query', 'visible', 'infrared', 'depth')):
            raise ValueError('New-run baseline query/image mismatch: ' + key)
        if key not in inference['routes']:
            raise ValueError('Missing new-run route: ' + key)


def observation_context(baseline, inference, config, legacy=None):
    """Identity shared by a real SE generator and this consuming selector."""
    if legacy is None:
        legacy, _ = _load_legacy(config)
    _validate_inputs(legacy.CORE, baseline, inference)
    provided = _get(config, 'image_manifest')
    required = sorted({q['visible'] for q in inference['queries'].values()})
    if provided is None:
        image_root = _get(config, 'image_root')
        if image_root is None:
            raise ValueError('Fresh observation signatures require image_root or image_manifest')
        provided = {name: filehash(legacy.resolve_image(image_root, name)) for name in required}
    image_hashes = {}
    for name in required:
        value = provided.get(name)
        if isinstance(value, dict):
            value = value.get('sha256')
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value.lower()):
            raise ValueError('Missing SHA256 of current image: ' + name)
        image_hashes[name] = value.lower()
    return {'version': VERSION, 'baseline_sha256': digest(baseline),
        'queries_sha256': digest(inference['queries']),
        'routes_sha256': digest(inference['routes']),
        'candidate_pools_sha256': digest(inference['candidate_pools']),
        'image_manifest_sha256': digest(image_hashes),
        'images': len(image_hashes), 'model': _get(config, 'model', 'qwen3.8-27b-fp8'),
        'core_source_sha256': hashlib.sha256(legacy.CORE_SOURCE.encode()).hexdigest()}


def preflight(baseline, inference, config):
    legacy, path = _load_legacy(config)
    context = observation_context(baseline, inference, config, legacy)
    core = legacy.CORE
    completion, completion_audit = core.compute_completion_patch(inference, baseline)
    allowed = core.r_multi_keys(inference)
    has_contextual_records = (isinstance(inference.get('se_records'), list)
        and inference.get('se_records_context') == context
        and inference.get('se_generation_audit', {}).get('complete') is True)
    generation_plan = _load_se().plan_se_generation(baseline, inference, config)
    return {'version': VERSION, 'context': context,
        'patch_source_sha256': filehash(path),
        'selection_rules_changed': False, 'fixed_baseline_hash_check_replaced': True,
        'completion': completion_audit, 'completion_patch': completion,
        'verification_keys': allowed, 'verification_prompt': legacy.VERIFY_PROMPT,
        'required_support_modes': sorted(SE_REQUIRED),
        'support_generation_plan': generation_plan,
        'support_generation_ready': callable(_get(config, 'se_provider')) or has_contextual_records or generation_plan['ready'],
        'historical_payload_loaded': False, 'reference_loaded': False}


def _support_records(baseline, inference, out, config, context):
    provider = _get(config, 'se_provider')
    if callable(provider):
        records, audit = provider(baseline, inference, out/'support_generation', config, context)
    else:
        records = inference.get('se_records')
        audit = inference.get('se_generation_audit')
        if records is None and audit is None:
            records, audit = _load_se().run_generation(baseline, inference, out/'support_generation', config, context)
        else:
            if not isinstance(records, list) or not isinstance(audit, dict):
                raise ValueError('Current-run support observations require both records and their generation audit')
            if inference.get('se_records_context') != context:
                raise ValueError('Support records belong to different images/baseline/candidates/model')
    if audit.get('complete') is not True or audit.get('context') != context:
        raise ValueError('Support generation did not attest a completed matching current-run context')
    missing = SE_REQUIRED - set(audit.get('modes_attempted', []))
    if missing:
        raise ValueError('Support generation silently omitted historical arms: ' + ','.join(sorted(missing)))
    if not isinstance(records, list):
        raise ValueError('Support generator must return a list of observations')
    for row in records:
        if row.get('key') not in baseline or row.get('mode') not in SE_REQUIRED:
            raise ValueError('Invalid current-run support observation key/mode')
        if row.get('status') == 'success' and not row.get('bbox'):
            raise ValueError('A successful support observation has no bbox')
    return records, audit


def run_stage(baseline, inference, output_dir, config):
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    legacy, source = _load_legacy(config)
    core = legacy.CORE
    context = observation_context(baseline, inference, config, legacy)
    plan = preflight(baseline, inference, config)
    if _get(config, 'plan_only', False):
        audit = {**plan, 'complete': False, 'plan_only': True, 'model_api_calls': 0}
        legacy.atomic_json(out/'00_PATCH_PLAN.json', audit)
        return copy.deepcopy(baseline), audit
    # Preflight mandatory SE generation before dispatching verifier requests.
    se_records, se_audit = _support_records(baseline, inference, out, config, context)
    completion, completion_audit = core.compute_completion_patch(inference, baseline)
    support, support_audit = core.select_support_expansion(inference, baseline, se_records, completion)
    allowed = core.r_multi_keys(inference)
    verifier_provider = _get(config, 'verification_provider')
    if callable(verifier_provider):
        verification_records, calls = verifier_provider(baseline, inference, allowed, out, config, context)
    else:
        args = SimpleNamespace(output_dir=out, image_root=_get(config, 'image_root'),
            verification='api-resume', retry_failed=bool(_get(config, 'retry_failed', False)),
            model=_get(config, 'model', 'qwen3.8-27b-fp8'),
            api_base=_get(config, 'api_base', 'http://127.0.0.1:6008/v1'),
            api_key_env=_get(config, 'api_key_env', 'QWEN_API_KEY'),
            timeout=float(_get(config, 'timeout', 300)), workers=int(_get(config, 'workers', 8)))
        if args.workers < 1 or args.timeout <= 0:
            raise ValueError('workers/timeout must be positive')
        payload = {'inference': {'queries': inference['queries']}}
        verification_records, calls = legacy.run_verification_api(args, payload, baseline, allowed)
    verification, verification_audit = core.build_verification_patch(baseline, verification_records, allowed)
    verified = core.merge_patches(baseline, verification, support)
    full_b = {row['key']: row['bbox'] for row in completion_audit['events']}
    combined = dict(full_b)
    combined.update({k: row['bbox'] for k, row in verified.items()
                     if row['bbox'] != baseline[k]['bbox']})
    result = core.merge_patches(baseline, {}, combined)
    for key, row in result.items():
        if not core.valid_box(row['bbox']):
            raise ValueError('Invalid live patch bbox: ' + key)
        if {f: v for f, v in row.items() if f != 'bbox'} != {f: v for f, v in baseline[key].items() if f != 'bbox'}:
            raise ValueError('Live patch changed non-bbox metadata: ' + key)
    files = legacy.write_bundle(result, out)
    verifier_map=verification_records if isinstance(verification_records,dict)else {r.get('key'):r for r in verification_records}
    failed_verification=[k for k in allowed if verifier_map.get(k,{}).get('status')!='success']
    observation_failures=bool(failed_verification or se_audit.get('completed_with_failed_observations'))
    audit = {'version': VERSION, 'complete': True, 'context': context,
        'completed_with_failed_observations':observation_failures,'failed_verification_keys':failed_verification,
        'patch_source_sha256': filehash(source), 'model': context['model'],
        'variant': 'b_verified', 'selection_rules_changed': False,
        'fixed_historical_baseline_gate_used': False, 'historical_payload_loaded': False,
        'reference_loaded': False, 'reference_membership_gate': False,
        'thresholds_reselected': False, 'query_count': len(result),
        'changed': sum(result[k]['bbox'] != baseline[k]['bbox'] for k in result),
        'model_api_calls': int(calls) + int(se_audit.get('model_api_calls', 0)),
        'simulated_transport_calls': int(se_audit.get('simulated_transport_calls', 0)),
        'completion': completion_audit, 'support': support_audit,
        'support_generation': se_audit, 'verification': verification_audit,
        'outputs': files, 'seconds': round(time.monotonic()-started, 3),
        'limitation': 'Fresh generator cohort/protocol must be separately attested. New responses are not '
            'claimed byte-identical to the historical8578-to8584 cached run.'}
    legacy.atomic_json(out/'00_FRESH_PATCH_8578_AUDIT.json', audit)
    return result, audit
