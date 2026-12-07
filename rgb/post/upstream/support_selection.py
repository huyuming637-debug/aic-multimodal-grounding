"""Compute same-image geometric completion and support votes."""
from __future__ import annotations
import collections
import copy
import hashlib
import json
import math
from maximin_geometry import find_maximin_box

VERSION='fixed8578_completion_se_and_verification_v1'
SUPPORT_ORIGINS=frozenset(('native_generation','rgb9_generation','specialist_independent_generation',
 'multimodal_response','depth_metric_selected','same_category_enumeration_member'))
SE_MODES=frozenset(('r1_union','r1_full','comp_scale05','r2_box','comp_direct',
 'r2_direct','r4_direct','r2_box2','comp_scale15'))
VERIFICATION_WINDOW=(.25,.85)

def valid_box(box):
 try:
  return len(box)==4 and all(math.isfinite(float(v))for v in box)and 0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1
 except (TypeError,ValueError,OverflowError):return False

def area(box):return (box[2]-box[0])*(box[3]-box[1])

def iou(a,b):
 if not valid_box(a)or not valid_box(b):return 0.
 inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
 return inter/max(1e-12,area(a)+area(b)-inter)

def contains(outer,inner):
 return outer[0]<=inner[0]+1e-9 and outer[1]<=inner[1]+1e-9 and outer[2]>=inner[2]-1e-9 and outer[3]>=inner[3]-1e-9

def baseline_signature(baseline):
 return hashlib.sha256(json.dumps(baseline,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def validate_baseline(baseline,expected_signature=None):
 if not isinstance(baseline,dict)or not baseline:raise ValueError('empty baseline')
 for key,entry in baseline.items():
  if not isinstance(entry,dict)or not valid_box(entry.get('bbox')):raise ValueError('invalid baseline box: '+str(key))
  if not all(f in entry for f in ('query','visible','infrared','depth')):raise ValueError('missing baseline metadata: '+str(key))
 signature=baseline_signature(baseline)
 if expected_signature is not None and signature!=expected_signature:raise ValueError('baseline does not match the fixed 8578 prediction input')
 return signature

def source_family(source):
 if source in ('a_full','d_full','scene_a_full'):return source
 if source.startswith('rgb9:'):return 'rgb9:'+source.split(':',1)[1].split('_')[0]
 return source.split(':')[0]

def plan_pairs(data,eligible_ids):
    result={}
    for key in sorted(eligible_ids):
        item=data['queries'][key];route=data['routes'][key]['route']
        if route!='ordinary':continue  # Do not silently redesign auxiliary/P2/count tasks.
        selected=data['baseline_predictions'][key]['bbox']
        raw=[r for r in data['candidate_pools'].get(key,[]) if r.get('new_model_response') is True
             and valid_box(r.get('bbox')) and r.get('status')=='success']
        alternatives=[]
        for candidate in raw:
            b=candidate['bbox'];overlap=iou(selected,b)
            if overlap>.5:continue
            ax=max(0,min(selected[2],b[2])-max(selected[0],b[0]));ay=max(0,min(selected[3],b[3])-max(selected[1],b[1]))
            a=(selected[2]-selected[0])*(selected[3]-selected[1]);c=(b[2]-b[0])*(b[3]-b[1])
            containment=ax*ay/min(a,c)
            kind='extent' if containment>=.8 and max(a,c)/min(a,c)>=1.5 else 'identity'
            support={source_family(r['source']) for r in raw if iou(r['bbox'],b)>.7}
            native=sum(source in support for source in ('a_full','d_full','scene_a_full'))
            alternatives.append((native,len(support),containment,overlap,tuple(b),kind,candidate))
        if not alternatives:continue
        # No IoU to reference or label is consulted. No wrong-box-only filtering.
        alternatives.sort(key=lambda x:(-x[0],-x[1],-x[2],-x[3],x[4]))
        chosen=alternatives[0]
        scene=item['visible']
        result[key]={'key':key,'query':item['query'],'item':dict(item),'baseline_bbox':list(selected),
                     'pair':[{'source':'current_selection','bbox':list(selected)},
                             {'source':chosen[6]['source'],'bbox':list(chosen[6]['bbox'])}],
                     'pairkind':chosen[5],'scene':scene,
                     'planning_version':'pair_planning_v1','alternative_source_family_support':chosen[1]}
    return result

def compute_completion_patch(inference,baseline):
 """Recompute genuine original B, then retain strict pure completion only."""
 validate_baseline(baseline)
 if set(inference['queries'])!=set(baseline):raise ValueError('query set differs from fixed baseline')
 data={name:copy.deepcopy(inference[name])for name in ('queries','routes','candidate_pools')}
 data['baseline_predictions']={k:{'bbox':list(v['bbox'])}for k,v in baseline.items()}
 plans=plan_pairs(data,set(data['queries']))
 all_b={}
 patch={}
 events=[]
 accepted=0
 for key,plan in plans.items():
  pair=[list(row['bbox'])for row in plan['pair']]
  result=find_maximin_box(pair,threshold=.5)
  if not result.get('accepted'):continue
  box=list(result['bbox'])
  if not valid_box(box)or not all(iou(box,witness)>.5 for witness in pair):continue
  accepted+=1
  old=baseline[key]['bbox']
  if box==old:continue
  all_b[key]=box
  keep=contains(box,old)and area(box)>area(old)+1e-12
  if keep:patch[key]=box
  events.append({'key':key,'pair':pair,'bbox':box,'min_iou':min(iou(box,w)for w in pair),
                 'completion_accepted':keep,'alternative_source':plan['pair'][1]['source']})
 return patch,{'method':'original_fixed_pair_maximin_then_pure_completion','planned_pairs':len(plans),
               'accepted_pairs':accepted,'b_changes':len(all_b),'completion_changes':len(patch),'events':events}

def _pool(inference,key):
 return [c for c in inference['candidate_pools'].get(key,[])if valid_box(c.get('bbox'))and c.get('origin')in SUPPORT_ORIGINS]

def support_features(inference,key,box):
 supporters=[c for c in _pool(inference,key)if iou(box,c['bbox'])>.7]
 return {'family_count':len({source_family(c.get('source')or'')for c in supporters}),
         'support_count':len(supporters),'support_sources':[c.get('source')for c in supporters]}

def select_support_expansion(inference,baseline,raw_records,completion_patch):
 """Use all matching raw outputs. No frozen-reference membership restriction.

 Select first success per(mode,key) in lexical-run/insertion order; rank eligible
 outputs by families, support count, area ratio; THEN require chosen ratio>=1.1.
 Pure-completion B has priority.
 """
 validate_baseline(baseline)
 seen=set()
 by_key=collections.defaultdict(list)
 order=sorted(enumerate(raw_records),key=lambda pair:(pair[1].get('provenance',{}).get('source_run',''),
                 pair[1].get('provenance',{}).get('source_record_index',pair[0]),pair[0]))
 for index,row in order:
  key,mode,box=row.get('key'),row.get('mode'),row.get('bbox')
  if key not in baseline or mode not in SE_MODES or row.get('status')!='success' or not box or(mode,key)in seen:continue
  seen.add((mode,key))
  old=baseline[key]['bbox']
  if not valid_box(box)or list(box)==list(old):continue
  ratio=area(box)/max(1e-12,area(old))
  if not 1.05<=ratio<=3.:continue
  support=support_features(inference,key,box)
  if support['support_count']<2:continue
  by_key[key].append({'key':key,'mode':mode,'bbox':list(box),'area_ratio':ratio,
                      'provenance':copy.deepcopy(row.get('provenance',{})),**support})
 se={}
 audit=[]
 for key,items in by_key.items():
  items.sort(key=lambda r:(-r['family_count'],-r['support_count'],r['area_ratio']))
  chosen=copy.deepcopy(items[0])
  chosen['candidate_count']=len(items)
  chosen['completion_priority']=key in completion_patch
  chosen['accepted']=chosen['area_ratio']>=1.1 and key not in completion_patch
  audit.append(chosen)
  if chosen['accepted']:se[key]=chosen['bbox']
 combined={k:list(v)for k,v in se.items()}
 combined.update({k:list(v)for k,v in completion_patch.items()})
 return combined,{'method':'support_ranked_expansion_after_pick_1p1_no_reference_gate',
                  'raw_mode_key_pairs':len(seen),'eligible_keys':len(by_key),'selected_se_only':len(se),
                  'completion_changes':len(completion_patch),'combined_changes':len(combined),'events':audit}

def r_multi_keys(inference):
 """Greedy candidate disagreement trigger, matching the original saved protocol."""
 keys=[]
 for key in inference['queries']:
  representatives=[]
  for candidate in _pool(inference,key):
   box=candidate['bbox']
   if all(iou(box,other)<.5 for other in representatives):representatives.append(box)
  if len(representatives)>=2:keys.append(key)
 return keys

def build_verification_patch(baseline,records,allowed_keys):
 """Fixed [.25,.85] acceptance; explicit generic R_multi allowed_keys, never labels."""
 validate_baseline(baseline)
 allowed=set(allowed_keys)
 patch={}
 audit=[]
 iterable=records.items()if isinstance(records,dict)else ((r.get('key'),r)for r in records)
 for key,row in iterable:
  if key not in baseline or key not in allowed:continue
  box=row.get('bbox')
  if row.get('status')!='success'or row.get('verdict')!='wrong'or not valid_box(box):continue
  overlap=iou(box,baseline[key]['bbox'])
  accepted=VERIFICATION_WINDOW[0]<=overlap<=VERIFICATION_WINDOW[1]
  audit.append({'key':key,'bbox':list(box),'iou_to_baseline':overlap,'accepted':accepted})
  if accepted:patch[key]=list(box)
 return patch,{'method':'r_multi_single_box_verification_fixed_window','window':list(VERIFICATION_WINDOW),
               'eligible_keys':len(allowed),'accepted':len(patch),'events':audit}

def merge_patches(baseline,verification_patch,support_completion_patch):
 """Baseline -> verifier -> support expansion / completion (highest priority)."""
 validate_baseline(baseline)
 patch={k:list(v)for k,v in verification_patch.items()}
 patch.update({k:list(v)for k,v in support_completion_patch.items()})
 out=copy.deepcopy(baseline)
 for key,box in patch.items():
  if key not in out or not valid_box(box):raise ValueError('invalid patch key or bbox')
  out[key]['bbox']=list(box)
 return out
