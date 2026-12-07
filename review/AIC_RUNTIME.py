"""CPU tools and a lossless-input adapter around the official OpenVLHarness loop."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import random
import sys
import threading
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw
from jsonschema import Draft7Validator
from jsonschema.exceptions import ValidationError

HERE = Path(__file__).resolve().parent
VENDOR = HERE / 'vendor/OpenVLHarness'
sys.path.insert(0, str(VENDOR))
from openvlharness.agent.agent import MainAgent
from openvlharness.contracts import ArtifactRef, CapabilityResult
from openvlharness.memory.store import MemoryStore
from openvlharness.services.models import ModelAdapter

from PROMPTS import SYSTEM, question
from SEMANTIC_GATE import gate_decision

VERSION = 'aic_openvl_v32_candidate_evidence_retry_v1'
CUSTOM_ALIAS = 'aic-qwen38-27b-fp8'


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def valid_box(box, scale=1):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in box)
            and 0 <= box[0] < box[2] <= scale and 0 <= box[1] < box[3] <= scale)


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (aa + ab - overlap)


def image_url(image):
    output = io.BytesIO()
    image.save(output, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(output.getvalue()).decode()


def original_url(path):
    raw = Path(path).read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        mime = Image.MIME[image.format]
        size = list(image.size)
    return f'data:{mime};base64,{base64.b64encode(raw).decode()}', size, hashlib.sha256(raw).hexdigest()


def resolve_task_images(task, image_path, image_root=None, require_exists=True):
    """Resolve required modalities without claiming pixel registration between them."""
    required = list(dict.fromkeys(['visible', *task.get('required_modalities', ['visible'])]))
    if any(name not in ('visible', 'infrared', 'depth') for name in required):
        raise ValueError('Unknown required image modality')
    result = {'visible': Path(image_path)}
    root = Path(image_root or task.get('image_root') or Path(image_path).parent).resolve()
    for modality in required:
        if modality == 'visible':
            continue
        relative = task.get(modality)
        if not relative:
            raise ValueError(f'Required {modality} image is missing from task metadata')
        relative = Path(str(relative).replace('\\', '/'))
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Auxiliary image paths must be relative to the dataset root')
        path = (root / relative).resolve()
        path.relative_to(root)
        result[modality] = path
    for modality, path in result.items():
        if require_exists and not path.is_file():
            raise FileNotFoundError(f'Required {modality} input not found: {path}')
    return result


def lossless_input_messages(items, system, prefix):
    parts = []
    for item in items:
        if item['type'] == 'image':
            value = item['value']
            url = value if value.startswith('data:image/') else original_url(value)[0]
            parts.append({'type': 'image_url', 'image_url': {'url': url}})
        else:
            parts.append({'type': 'text', 'text': item['value']})
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': parts}]


def install_adapter(served_model):
    """Install one process-local profile; leave the vendored source untouched."""
    import openvlharness.agent.agent as agent_module
    import openvlharness.services.models as models
    if not hasattr(models, '_aic_original_load_profile'):
        models._aic_original_load_profile = models.load_profile
    base_loader = models._aic_original_load_profile

    def load_profile(alias):
        if alias != CUSTOM_ALIAS:
            return base_loader(alias)
        profile = base_loader('qwen3-vl-8b-instruct')
        profile.update(model_id=served_model, context_policy='provider_enforced',
                       final_answer='answer_tag_or_text', extra_final_request=False,
                       continue_empty_answer=False, context_error_fallback=False)
        profile['allowed_options'] = ['max_tokens', 'temperature', 'top_p', 'chat_template_kwargs']
        return profile

    models.load_profile = load_profile
    agent_module.input_messages = lossless_input_messages


class ArtifactStore:
    """Store repeated images once and preserve reconstructable native requests."""
    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()

    def externalize(self, value):
        if isinstance(value, str) and value.startswith('data:image/') and ';base64,' in value:
            header, encoded = value.split(',', 1)
            raw = base64.b64decode(encoded)
            sha = hashlib.sha256(raw).hexdigest()
            suffix = {'data:image/png;base64': '.png', 'data:image/jpeg;base64': '.jpg',
                      'data:image/webp;base64': '.webp'}.get(header, '.image')
            target = self.root / 'images' / (sha + suffix)
            with self.lock:
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw)
            return 'artifact://' + str(target.relative_to(self.root)).replace('\\', '/')
        if isinstance(value, dict):
            return {key: self.externalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.externalize(item) for item in value]
        return value


class NativeRequester:
    def __init__(self, endpoint, key, task_id, store, timeout=600, retries=1, probe=False):
        self.endpoint = endpoint.rstrip('/')
        if not self.endpoint.endswith('/chat/completions'):
            self.endpoint += '/chat/completions' if self.endpoint.endswith('/v1') else '/v1/chat/completions'
        self.key = key
        self.task_id = task_id
        self.store = store
        self.timeout = timeout
        self.retries = retries
        self.probe = probe
        self.number = 0
        self.attempts = 0

    def __call__(self, payload):
        self.number += 1
        payload['parallel_tool_calls'] = False
        payload['return_token_ids'] = True
        if self.probe and self.number == 1:
            payload['tool_choice'] = {'type': 'function', 'function': {'name': 'Inspect_Region'}}
        elif self.probe:
            # The probe tests the native tool round trip, not visual improvement.
            # Some server parsers discard another generated XML tool call when
            # tool_choice=none. End the probe with an explicit final-only turn.
            payload.pop('tools', None)
            payload['tool_choice'] = 'none'
            payload['messages'] = [*payload['messages'], {'role':'user','content':
                'INTERFACE PROBE ONLY: the crop has been returned. Finish now without another tool call. '
                'Return <answer>{"decision":"keep","candidate_id":null,"bbox_2d":null,'
                '"observations":["Native crop returned"],"contradiction":"",'
                '"decisive_condition":"native image and coordinate round trip",'
                '"uncertainty":"interface probe, not a visual correction"}</answer>.'}]
        elif self.number >= getattr(self, 'final_turn', 4):
            payload.pop('tools', None)
            payload['tool_choice'] = 'none'
            payload['messages'] = [*payload['messages'], {'role':'user','content':
                'FINAL REVIEW TURN: no further tool calls are available. Use only the evidence already '
                'observed to return the final <answer> JSON now. If the decisive condition remains '
                'unresolved, decision must be keep with an explicit uncertainty. Do not emit tool XML.'}]
        prefix = self.store.root / 'requests' / self.task_id / f'{self.number:03d}'
        atomic(prefix.with_suffix('.request.json'), self.store.externalize(payload))
        headers = {'Content-Type': 'application/json'}
        if self.key and self.key not in ('empty', 'none'):
            headers['Authorization'] = 'Bearer ' + self.key
        for attempt in range(self.retries + 1):
            self.attempts += 1
            started = time.monotonic()
            try:
                response = requests.post(self.endpoint, json=payload, headers=headers, timeout=self.timeout)
                response.raise_for_status()
                result = response.json()
                atomic(prefix.with_suffix(f'.response{attempt}.json'), result)
                atomic(prefix.with_suffix(f'.audit{attempt}.json'), {
                    'request_sha256': digest(payload), 'elapsed_seconds': time.monotonic() - started,
                    'http_status': response.status_code, 'endpoint': self.endpoint})
                return result
            except (requests.RequestException, ValueError) as exc:
                atomic(prefix.with_suffix(f'.error{attempt}.json'), {
                    'error': str(exc), 'elapsed_seconds': time.monotonic() - started})
                if attempt == self.retries:
                    raise RuntimeError(f'Model request failed after {attempt + 1} attempts: {exc}') from exc
                time.sleep(min(2 ** attempt, 5))


def candidates_for(task):
    candidates = []
    current = task['current_bbox']
    observed = [(x.get('sources', []), x['bbox']) for x in task.get('candidates', [])]
    for sources, box in [(['current'], current), *observed]:
        if not valid_box(box):
            raise ValueError('Illegal prepared candidate')
        if any(box == c['bbox'] for c in candidates):
            continue
        candidates.append({'bbox': list(box), 'sources': sources})
    seed = int(hashlib.sha256(task['key'].encode()).hexdigest()[:12], 16)
    random.Random(seed).shuffle(candidates)
    current_id = None
    for index, row in enumerate(candidates, 1):
        row['id'] = f'C{index}'
        row['bbox_2d'] = [v * 1000 for v in row['bbox']]
        if row['sources'] == ['current']:
            current_id = row['id']
    return candidates, current_id


def function_schema(name, description, properties, required=()):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', 'properties': properties, 'required': list(required),
                           'additionalProperties': False}}}


BOX1000 = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}


class ReviewTool:
    def __init__(self, schema, callback):
        self.schema, self.callback = schema, callback
        self.name = schema['function']['name']
        self.validator = Draft7Validator(schema['function']['parameters'])

    def public_schema(self):
        return copy.deepcopy(self.schema)

    def invoke(self, call, memory):
        try:
            self.validator.validate(call.arguments)
            data, images = self.callback(call.arguments)
            evidence = [{'type': 'text', 'text': json.dumps(data, ensure_ascii=False)}]
            refs = []
            for url in images:
                ref = memory.register_image(url, provenance=self.name)
                refs.append(ref)
                evidence.append({'type': 'image_url', 'image_url': {'url': url}})
            data = {**data, 'image_refs': refs}
            evidence[0]['text'] = json.dumps(data, ensure_ascii=False)
            payload = {'ok': True, 'tool_name': self.name, 'tool_call_id': call.call_id,
                       'result': data, 'error': None}
            return CapabilityResult(ok=True, data=data, payload=payload, evidence=evidence,
                artifact_refs=[ArtifactRef('image', ref) for ref in refs],
                prepared={'image_refs': refs})
        except (ValidationError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
            payload = {'ok': False, 'tool_name': self.name, 'tool_call_id': call.call_id,
                       'result': None, 'error': {'code': 'invalid_observation', 'message': str(exc)}}
            return CapabilityResult(ok=False, error=payload['error'], payload=payload)


def make_tools(task, image_path, candidates, history_path, image_paths=None):
    paths = image_paths or {'visible': Path(image_path)}
    sources = {}
    for modality, path in paths.items():
        with Image.open(path) as image:
            sources[modality] = image.convert('RGB')
    source = sources['visible']
    width, height = source.size
    indexed = {row['id']: row for row in candidates}

    def inspect(args):
        modality = args.get('modality', 'visible')
        if modality not in sources:
            raise ValueError('Requested modality is not available for this task')
        crop_source = sources[modality]
        width, height = crop_source.size
        box = args['bbox_2d']
        if not valid_box(box, 1000):
            raise ValueError('Crop must be original-image xyxy on 0-1000')
        pad = args.get('padding', 30)
        if not math.isfinite(pad) or pad < 0 or pad > 500:
            raise ValueError('Padding must be 0-500')
        left = max(0, math.floor((box[0] - pad) * width / 1000))
        top = max(0, math.floor((box[1] - pad) * height / 1000))
        right = min(width, math.ceil((box[2] + pad) * width / 1000))
        bottom = min(height, math.ceil((box[3] + pad) * height / 1000))
        if left >= right or top >= bottom:
            raise ValueError('Empty crop')
        return {'parent': f'original_{modality}', 'modality': modality,
                'coordinate_space': f'{modality}_image_0_1000', 'original_size': [width, height],
                'crop_pixels_xyxy': [left, top, right, bottom], 'crop_size': [right-left, bottom-top],
                'mapping': 'original_pixel_x=left+crop_pixel_x; original_pixel_y=top+crop_pixel_y',
                'rgb_pixel_registration': 'not_verified; this mapping applies only to the selected modality',
                'purpose': args.get('purpose', ''), 'image_encoding': 'lossless_png'}, [image_url(crop_source.crop((left, top, right, bottom)))]

    def inspect_modality(args):
        modality = args['modality']
        if modality not in paths:
            raise ValueError('Requested modality is not available for this task')
        url, size, sha = original_url(paths[modality])
        return {'modality': modality, 'original_size': size, 'source_sha256': sha,
                'encoding': 'original_source_bytes', 'rgb_pixel_registration': 'not_verified',
                'purpose': args.get('purpose', '')}, [url]

    def view(args):
        ids = args.get('candidate_ids', list(indexed))
        if not ids or len(ids) > 16 or any(key not in indexed for key in ids):
            raise ValueError('Select between 1 and 16 existing candidate IDs')
        image = source.copy()
        draw = ImageDraw.Draw(image)
        for key in ids:
            box = indexed[key]['bbox']
            xy = [box[0]*width, box[1]*height, box[2]*width, box[3]*height]
            draw.rectangle(xy, outline='#00D7F0', width=3)
            x, y = max(0,xy[0]), max(0,xy[1]-16)
            draw.rectangle((x,y,x+34,y+15),fill='black')
            draw.text((x+2,y+1),key,fill='white')
        return {'coordinate_space':'visible_image_0_1000', 'candidates':[
            {'id':key,'bbox_2d':indexed[key]['bbox_2d']} for key in ids]}, [image_url(image)]

    def history(args):
        data = read(history_path) if history_path and Path(history_path).is_file() else {'history':task.get('history',[])}
        stage = args.get('stage','all')
        offset = args.get('offset', 0)
        limit = args.get('limit', 4)
        max_chars = args.get('max_chars', 16000)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError('History offset must be nonnegative; limit must be 1-20')
        if type(max_chars) is not int or not 2000 <= max_chars <= 48000:
            raise ValueError('History max_chars must be 2000-48000')
        entries=[]
        for section,value in data.items():
            if not isinstance(value,list):
                continue
            for row in value:
                if stage == 'all' or stage.lower() in json.dumps(row,ensure_ascii=False).lower():
                    entries.append({'section':section,'record':row})
        selected=[]
        used=0
        for entry in entries[offset:offset+limit]:
            encoded=json.dumps(entry,ensure_ascii=False)
            if used+len(encoded)>max_chars:
                remaining=max_chars-used
                if remaining<500:
                    break
                selected.append({'section':entry['section'],'truncated':True,
                                 'record_excerpt':encoded[:max(0,remaining-150)],
                                 'note':'Explicit excerpt; request a specific stage to avoid loading unrelated records.'})
                used=max_chars
                break
            selected.append(entry)
            used+=len(encoded)
        return {'warning':'Previous model explanations are unverified observations.', 'requested_stage':stage,
                'cutoff':data.get('cutoff','v32_conflict'), 'availability':data.get('availability',{}),
                'matching_entries':len(entries),'offset':offset,'returned_entries':len(selected),
                'next_offset':offset+len(selected) if offset+len(selected)<len(entries) else None,
                'records':selected}, []

    def compare(args):
        a, b = indexed[args['candidate_a']]['bbox'], indexed[args['candidate_b']]['bbox']
        aa, ab = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
        overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
        return {'iou':iou(a,b),'area_a':aa,'area_b':ab,'area_ratio':max(aa,ab)/min(aa,ab),
                'intersection_over_smaller':overlap/min(aa,ab),
                'interpretation':'Geometry cannot establish that two boxes describe the same physical entity.'}, []

    def sort_members(args):
        members=args['members']
        if not members or len(members)>100:
            raise ValueError('Supply 1-100 directly observed members')
        seen=set()
        for member in members:
            if member['id'] in seen or not valid_box(member['bbox_2d'],1000):
                raise ValueError('Member IDs must be unique and coordinates valid')
            seen.add(member['id'])
        uncertain=[m['id'] for m in members if m['qualifies']=='uncertain']
        eligible=[m for m in members if m['qualifies']=='yes']
        entities={}
        for member in eligible:
            # Entity IDs are explicit visual claims by the model, never inferred by IoU.
            entities.setdefault(member['entity_id'],[]).append(member)
        axis=args['axis']; index=0 if axis=='x' else 1
        items=[]
        for entity, observations in entities.items():
            positions=[(m['bbox_2d'][index]+m['bbox_2d'][index+2])/2 for m in observations]
            items.append({'entity_id':entity,'observation_ids':[m['id'] for m in observations],
                          'position':sum(positions)/len(positions)})
        items.sort(key=lambda row:row['position'],reverse=args['direction']=='descending')
        ambiguous=[(items[i]['entity_id'],items[i+1]['entity_id']) for i in range(len(items)-1)
                   if abs(items[i]['position']-items[i+1]['position'])<2]
        return {'ordered_entities':items,'uncertain_members':uncertain,'ambiguous_positions':ambiguous,
                'note':'The program sorts your observed membership; it does not detect missing or misclassified objects.'}, []

    schemas=[
        (function_schema('Inspect_Region','Inspect a lossless crop of a selected ORIGINAL modality; its pixel mapping is not a cross-modal registration.',
            {'bbox_2d':BOX1000,'padding':{'type':'number'},'purpose':{'type':'string'},
             'modality':{'type':'string','enum':list(paths)}},['bbox_2d']),inspect),
        (function_schema('Inspect_Modality','Inspect the full original visible, infrared or depth input when available. Do not copy auxiliary coordinates to RGB without verified alignment.',
            {'modality':{'type':'string','enum':list(paths)},'purpose':{'type':'string'}},['modality']),inspect_modality),
        (function_schema('View_Candidates','Render chosen candidate boxes together on the complete original image.',
            {'candidate_ids':{'type':'array','items':{'type':'string'}}}),view),
        (function_schema('Read_History','Read prior stage boxes and fallible model observations for this query.',
            {'stage':{'type':'string'},'offset':{'type':'integer','minimum':0},
             'limit':{'type':'integer','minimum':1,'maximum':20},
             'max_chars':{'type':'integer','minimum':2000,'maximum':48000}}),history),
        (function_schema('Compare_Boxes','Compute candidate geometry without asserting semantic correctness.',
            {'candidate_a':{'type':'string'},'candidate_b':{'type':'string'}},['candidate_a','candidate_b']),compare),
        (function_schema('Sort_Observed_Members','Sort an explicitly observed qualifying member list. Same entity IDs merge observations only when you visually establish the same entity.',
            {'members':{'type':'array','items':{'type':'object','properties':{
                'id':{'type':'string'},'entity_id':{'type':'string'},'bbox_2d':BOX1000,
                'qualifies':{'type':'string','enum':['yes','no','uncertain']}},
                'required':['id','entity_id','bbox_2d','qualifies'],'additionalProperties':False}},
             'axis':{'type':'string','enum':['x','y']},'direction':{'type':'string','enum':['ascending','descending']}},
            ['members','axis','direction']),sort_members),
    ]
    return {schema['function']['name']:ReviewTool(schema,callback) for schema,callback in schemas}


def build_review_agent(task, image_path, inputs_dir, args, store, requester=None):
    candidates,current_id=candidates_for(task)
    history_value=task.get('history_file')
    history_path=(Path(inputs_dir)/history_value).resolve() if history_value else None
    if history_path:
        history_path.relative_to(Path(inputs_dir).resolve())
    image_paths=resolve_task_images(task,image_path,getattr(args,'image_root',None))
    tools=make_tools(task,image_path,candidates,history_path,image_paths)
    if requester is None:
        requester = NativeRequester(args.api_base, args.api_key, task['key'], store,
                                    args.timeout, args.retries, getattr(args, 'probe', False))
    requester.final_turn = args.max_iterations
    adapter=ModelAdapter({'alias':CUSTOM_ALIAS,'base':args.api_base,'key':args.api_key,
        'max_tokens':args.max_tokens,'temperature':0,'top_p':1,
        'chat_template_kwargs':{'enable_thinking':bool(args.thinking)}},requester=requester)
    agent=MainAgent(adapter,tools,lambda:MemoryStore(modules=('image','tool_context'),emit_policy='on_change'),
                    SYSTEM,'{user_query}',max_iterations=args.max_iterations,paired_sampling_seed=True)
    messages=[]
    images={}
    for modality,path in image_paths.items():
        url,size,sha=original_url(path)
        messages.extend([{'type':'text','value':f'ORIGINAL {modality.upper()} IMAGE; separate coordinate system, registration not verified'},
                         {'type':'image','value':url}])
        images[modality]={'sha256':sha,'size':size,'encoding':url.split(';')[0][5:]}
    messages.append({'type':'text','value':question(task,candidates,current_id)})
    return agent,messages,candidates,{'modalities':images,**images['visible']}


def parse_decision(prediction, task, candidates):
    answer = prediction.strip()
    # The service can return a duplicate, orphaned closing answer tag.
    if answer.endswith('</answer>'):
        answer = answer.removesuffix('</answer>').rstrip()
    body = json.loads(answer)
    if not isinstance(body,dict) or body.get('decision') not in ('keep','switch','new'):
        raise ValueError('Final answer is not a supported decision object')
    row = {'status':'success', 'decision':'keep', 'bbox':list(task['current_bbox']),
           'observations':body.get('observations',[]), 'model_decision':body}
    if body['decision'] == 'keep':
        return row
    chosen = next((c for c in candidates if c['id'] == body.get('candidate_id')), None)
    if chosen is not None:
        row['proposed_bbox'] = chosen['bbox']
    allowed = task.get('retry_candidate_ids') or []
    if body['decision'] != 'switch' or chosen is None or chosen['id'] not in allowed:
        verdict = {'accepted': False, 'reason': 'replacement_not_in_frozen_candidates'}
    elif not body.get('observations') or not body.get('contradiction') or not body.get('decisive_condition'):
        verdict = {'accepted': False, 'reason': 'missing_observed_condition_or_contradiction'}
    else:
        verdict = gate_decision(task, candidates, body)
    row['evidence_gate'] = verdict
    if verdict['accepted']:
        row.update(decision='switch', bbox=list(chosen['bbox']))
    else:
        row['acceptance_guard'] = verdict['reason']
    return row
