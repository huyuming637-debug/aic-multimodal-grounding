"""Direct prompts, same-image Scene context, and numbered pair construction."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import PurePosixPath

from prompts import ab_pair_verifier_prompt, build_a_fast_prompt, build_d_fast_prompt, build_a_scene_prompt

SEED = 20261105

def rng(*parts):
    seed = hashlib.sha256(('|'.join(map(str, (SEED,) + parts))).encode()).digest()
    return random.Random(int.from_bytes(seed, 'big'))


def image_round_robin(rows, count, key):
    """Cover images/videos rather than taking the first videos in source order."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['relative_image']].append(row)
    images = sorted(groups)
    rng(key, 'images').shuffle(images)
    for image in images:
        rng(key, image).shuffle(groups[image])
    selected = []
    depth = 0
    while len(selected) < count:
        added = 0
        for image in images:
            if depth < len(groups[image]):
                selected.append(groups[image][depth])
                added += 1
                if len(selected) == count:
                    break
        if not added:
            raise ValueError(f'Not enough eligible source rows for {key}: {len(selected)} < {count}')
        depth += 1
    return selected


def make_record(task, row, prompt, images, answer, meta):
    # Metadata is for audits only; model input is ONLY messages + images.
    return {'task': task, 'messages': [
        {'role': 'user', 'content': '\n'.join(['<image>'] * len(images)) + '\n' + prompt},
        {'role': 'assistant', 'content': json.dumps(answer, separators=(',', ':'))}],
        'images': images,
        '_meta': {'id': f"{task}:{row['id']}", 'target_id': row['id'],
                  'video': row['source_sequence'], 'split': row['split'],
                  'relative_image': row['relative_image'], **meta}}


def direct_records(rows, n, image_root, key):
    selected = image_round_robin(rows, n, key)
    records = []
    for i, row in enumerate(selected):
        task = 'direct_a' if i % 2 == 0 else 'direct_d'
        fn = build_a_fast_prompt if task == 'direct_a' else build_d_fast_prompt
        records.append(make_record(task, row, fn(row['query']),
                                   [(PurePosixPath(image_root) / row['relative_image']).as_posix()],
                                   {'bbox_2d': row['bbox_2d']}, {}))
    return records


def scene_records(rows, by_image, n, image_root, key):
    eligible = [r for r in rows if len(by_image[r['relative_image']]) >= 3]
    records = []
    for row in image_round_robin(eligible, n, key):
        siblings = [s for s in by_image[row['relative_image']] if s['id'] != row['id']]
        gen = rng(key, row['id'], 'context')
        count = gen.randint(2, min(4, len(siblings)))
        chosen = gen.sample(siblings, count)
        prompt, actual_count = build_a_scene_prompt(row['id'], row['query'],
                                                   [(s['id'], s['query']) for s in chosen])
        assert actual_count == count
        records.append(make_record('scene', row, prompt,
                                   [(PurePosixPath(image_root) / row['relative_image']).as_posix()],
                                   {'bbox_2d': row['bbox_2d']},
                                   {'context_ids': [s['id'] for s in chosen],
                                    'context_count': count}))
    return records


def ab_records(rows, by_image, count, image_root, data_root, key):
    assert count % 2 == 0
    eligible = [r for r in rows if len(by_image[r['relative_image']]) >= 2]
    records, recipes = [], []
    for row in image_round_robin(eligible, count // 2, key):
        others = [s for s in by_image[row['relative_image']] if s['id'] != row['id']]
        negative = rng(key, row['id'], 'negative').choice(others)
        siblings = [(s['id'], s['query']) for s in others]
        prompt = ab_pair_verifier_prompt(row['query'], siblings, variant='primary')
        pair_id = hashlib.sha256(f"{key}|{row['id']}|{negative['id']}".encode()).hexdigest()[:20]
        first_correct_label = rng(key, row['id'], 'permutation').choice([1, 2])
        for permutation, correct_label in enumerate([first_correct_label, 3 - first_correct_label]):
            asset_id = f'{pair_id}_{permutation}'
            full_rel = f'data/rendered_ab/{asset_id}_full.jpg'
            zoom_rel = f'data/rendered_ab/{asset_id}_zoom.jpg'
            images = [(PurePosixPath(data_root) / p).as_posix() for p in [full_rel, zoom_rel]]
            label_to_idx = {1: 0 if correct_label == 1 else 1,
                            2: 1 if correct_label == 1 else 0}
            rec = make_record('ab', row, prompt, images, {'choice': correct_label},
                              {'pair_id': pair_id, 'negative_id': negative['id'],
                               'permutation': permutation, 'correct_label': correct_label,
                               'asset_id': asset_id})
            rec['_meta']['id'] += f':{permutation}'
            records.append(rec)
            recipes.append({'asset_id': asset_id, 'pair_id': pair_id, 'split': row['split'],
                            'relative_image': row['relative_image'],
                            'source_image': (PurePosixPath(image_root) / row['relative_image']).as_posix(),
                            'width': row['width'], 'height': row['height'],
                            # Same normalized input expected by production drawing helpers.
                            'boxes': [row['bbox_xyxy_normalized_exact'], negative['bbox_xyxy_normalized_exact']],
                            'label_to_idx': label_to_idx,
                            'full_relative_path': full_rel, 'zoom_relative_path': zoom_rel})
    return records, recipes


