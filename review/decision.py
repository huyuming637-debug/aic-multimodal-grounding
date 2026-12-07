from collections import Counter
from pathlib import Path
import time
from AIC_RUNTIME import atomic, build_review_agent, parse_decision

VISUAL_TOOLS = {'Inspect_Region', 'Inspect_Modality', 'View_Candidates'}


def source_role(task):
    return task.get('source_model_role', task.get('model_role'))


def one(task, image_path, inputs_dir, args, store):
    started = time.monotonic()
    trace = Path('trajectories') / (task['key'] + '.json')
    requester = None
    tool_successes = []
    tool_names = []
    try:
        agent, messages, candidates, image = build_review_agent(task, image_path, inputs_dir, args, store)
        if {m: v['sha256'] for m, v in image['modalities'].items()} != args.task_bindings[task['key']]['image_sha256']:
            raise ValueError('Original image content changed after the per-task input signature was frozen')
        requester = agent.adapter.requester
        result = agent.generate(messages, task_id=task['key'])
        record = result['extra_records']
        atomic(store.root / trace, store.externalize({
            'key': task['key'], 'image': image,
            'source_model_identity': task.get('source_model_identity', task.get('model_identity')),
            'reviewer_identity': args.attested_model_identity,
            'candidates': candidates, **record}))
        tool_names = [c['name'] for turn in record['trajectory']['chat_history']
                      for c in turn['assistant'].get('tool_calls', [])]
        tool_successes = [response['tool_name'] for turn in record['trajectory']['chat_history']
                          for response in turn['tool_responses'] if response.get('ok')]
        if record['trajectory'].get('error'):
            raise ValueError(record['trajectory']['error'])
        row = parse_decision(result['prediction'], task, candidates)
        row['usage'] = record.get('usage', {})
        row['tools'] = tool_names
        visual_count = sum(name in VISUAL_TOOLS for name in tool_successes)
        row['successful_tools'] = dict(Counter(tool_successes))
        row['successful_visual_observations'] = visual_count
        row['review_mode'] = 'tool_assisted' if visual_count else 'full_image_only'
        if args.probe and 'Inspect_Region' not in tool_successes:
            raise ValueError('Probe did not execute a successful native Inspect_Region call')
        if row['decision'] == 'switch':
            current_id = next(c['id'] for c in candidates if c['bbox'] == task['current_bbox'])
            compared_pair = {current_id, row['model_decision']['candidate_id']}
            shows_pair = any(
                response.get('ok') and response.get('tool_name') == 'View_Candidates'
                and compared_pair <= {c['id'] for c in response['result']['candidates']}
                for turn in record['trajectory']['chat_history']
                for response in turn['tool_responses']
            )
            if not shows_pair:
                row.update(decision='keep', bbox=list(task['current_bbox']),
                           acceptance_guard='no_paired_rgb_candidate_observation')
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        row = {'status': 'failed', 'decision': 'keep', 'bbox': list(task['current_bbox']),
               'review_mode': 'failed', 'tools':tool_names,
               'successful_tools':dict(Counter(tool_successes)),
               'successful_visual_observations':sum(name in VISUAL_TOOLS for name in tool_successes),
               'error': f'{type(exc).__name__}: {exc}'}
    row.update(key=task['key'], retry_arm=task.get('retry_arm'), retry_split=task.get('retry_split'),
               source_model_role=source_role(task),
               reviewer=args.reviewer, reviewer_identity=args.attested_model_identity,
               elapsed_seconds=time.monotonic() - started,
               http_attempts=requester.attempts if requester else 0)
    if (store.root / trace).exists():
        row['trajectory_path'] = trace.as_posix()
    return row


