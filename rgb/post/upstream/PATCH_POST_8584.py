from __future__ import annotations
import argparse, base64, collections, copy, gzip, hashlib, json, math, os
from pathlib import Path
import sys, time, types, zipfile
VERSION='post_8584_contrast_and_detector_risk_v1'
RULES_SOURCE = (Path(__file__).parent / 'contrast_routing.py').read_text(encoding='utf8')

ORDER_SOURCE = (Path(__file__).parent / 'ordinal_geometry.py').read_text(encoding='utf8')

CONTRAST_SOURCE = (Path(__file__).parent / 'image_contrast.py').read_text(encoding='utf8')

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()


def filehash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(source,name):
    obj=types.ModuleType(name);exec(compile(source,name,'exec'),obj.__dict__);return obj
RULES=module(RULES_SOURCE,'frozen_risk_rules')
ORDER=module(ORDER_SOURCE,'frozen_order_parser')


def inventory_rank(inventory,order):
    if not inventory or inventory.get('status')!='success':return None,'inventory_unavailable'
    if order['modifiers']or order['target_noun']!=order['category']:return None,'not_plain_category'
    boxes=inventory['boxes'];ids=[r.get('id')for r in boxes]
    if len(ids)!=len(set(ids))or any(not isinstance(i,str)or not i for i in ids):raise ValueError('Invalid inventory IDs')
    if any(not RULES.valid(r.get('bbox'))for r in boxes):raise ValueError('Invalid detector box')
    rows=sorted(boxes,key=lambda r:((r['bbox'][0]+r['bbox'][2])/2,r['id']),reverse=order['direction']=='right_to_left')
    rank=order['rank']
    if type(rank)is not int or rank<1:raise ValueError('Invalid ordinal rank')
    if len(rows)<rank:return None,'not_enough_instances'
    index=rank-1;center=lambda r:(r['bbox'][0]+r['bbox'][2])/2
    for neighbor in(index-1,index+1):
        if 0<=neighbor<len(rows)and abs(center(rows[index])-center(rows[neighbor]))<=.01:
            return None,'ambiguous_horizontal_order'
    return list(rows[index]['bbox']),'selected:'+rows[index]['id']


def make_row(key,payload,baseline):
    item=payload['queries'][key];route=payload['routes'][key]
    return {'query':item['query'],'bbox':baseline[key]['bbox'],
            'route':route['route']if isinstance(route,dict)else route,
            'image_size':payload['image_sizes'][item['visible']],
            'candidates':payload['candidates'].get(key,[])}


def selectors(payload,baseline):
    cpu=[];ordinal=[];orders={}
    for key in sorted(payload['queries']):
        row=make_row(key,payload,baseline)
        if 'thin_precision'in RULES.flags(row):cpu.append(key)
        order,_=ORDER.parse_order(row['query'],row['route'])
        if order and RULES.nonnested_alternatives(row):ordinal.append(key);orders[key]=order
    return cpu,ordinal,orders

