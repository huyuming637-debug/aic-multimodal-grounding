"""Collect real A, D, Scene, multiscale and auxiliary observations from this run."""
from __future__ import annotations
import argparse, collections, hashlib, json, math
from pathlib import Path

VERSION = 'current_run_raw_candidates_v1'

from routing.target import choose_route, rule_classify, RULE_VERSION


def valid_box(box):
    return (isinstance(box,(list,tuple)) and len(box)==4 and
            all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)for x in box)
            and 0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1)

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _validate_final(queries,final):
    if set(queries)!=set(final):raise ValueError('Original final must cover exactly the requested query keys')
    for key,row in final.items():
        if not valid_box(row.get('bbox')):raise ValueError('Invalid original final bbox: '+key)
        if any(row.get(f,'')!=queries[key].get(f,'')for f in ['query','visible','infrared','depth']):
            raise ValueError('Original final has different input metadata: '+key)

def build_inference(queries,original_dir):
    """Return current-run baseline, routes and raw candidate_pools/candidates.

    ``original_dir`` is the caller's live/resumed original run folder. This
    function does not fall back to the package's archived raw_cache directory.
    The caller must bind that run to its image/query signatures before reuse.
    """
    if not isinstance(queries,dict)or not queries:raise ValueError('queries must be a nonempty mapping')
    root=Path(original_dir).resolve();state_path=root/'fresh_checkpoint.json'
    if not state_path.is_file():raise FileNotFoundError('This run has no fresh_checkpoint.json: '+str(root))
    choices=[root/'FINAL_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT/submission_V3_2_CONFLICT_ONLY_NO_ADDED_IR_EXTENT.json',
             root/'submission_original_8578.json']
    final_path=next((p for p in choices if p.is_file()),None)
    if final_path is None:raise FileNotFoundError('This original run has no completed final; finish/resume it first')
    state=read(state_path);baseline=read(final_path);_validate_final(queries,baseline)
    if state.get('query_count')not in (None,len(queries)):raise ValueError('Original state query_count mismatch')
    routes={}
    for key,row in queries.items():
        classification=rule_classify(row['query'])
        routes[key]={'classification':classification,'route':choose_route(classification),'rule_version':RULE_VERSION}
    pools={key:[]for key in queries}
    def add(key,box,source,origin,new_response=True,status='success'):
        if key not in pools or status!='success' or not valid_box(box):return
        route=routes[key]['route']
        pools[key].append({'bbox':list(box),'status':'success','source':source,'origin':origin,
            'new_model_response':bool(new_response),'independent_model':False,
            'subset':'auxiliary'if route in ('ir','depth','ir_depth')else'ordinary',
            'source_checkpoint':'fresh_checkpoint.json'})
    # Match the historical source order. Never append derived selected boxes as
    # independently generated observations or manufacture native votes.
    for key in queries:
        for name in ['a_full','d_full','scene_a_full']:
            row=state.get(name,{}).get(key,{})
            copied=bool(row.get('fallback')or row.get('fallback_source')or row.get('soft_completed')
                        or row.get('_no_box_virtual')or row.get('status')=='scene_fallback_to_A')
            if not copied:add(key,row.get('bbox'),name,'native_generation',True,row.get('status'))
        row=state.get('ir_joint',{}).get(key,{})
        add(key,row.get('bbox'),'ir_joint','multimodal_response',True,row.get('status'))
        dep=state.get('depth_special',{}).get(key,{})
        add(key,dep.get('bbox'),'depth_special','depth_metric_selected',False,dep.get('status'))
        rgb=state.get('rgb9_extra',{}).get(key,{}).get('predictions',{})
        ordered=[n for n in ['A_832','D_832','SceneA_832','A_1080','D_1080','SceneA_1080']if n in rgb]
        ordered.extend(n for n in rgb if n not in ordered)
        for name in ordered:
            row=rgb[name]
            add(key,row.get('bbox'),'rgb9:'+name,'rgb9_generation',True,row.get('status'))
        rescue=state.get('no_box_rescue',{}).get(key,{})
        add(key,rescue.get('bbox'),'no_box_rescue','multimodal_response',True,rescue.get('status'))
        enum=dep.get('enumeration',{})
        if enum.get('status')=='success':
            for i,b in enumerate(enum.get('boxes',[])):
                add(key,b,'depth_enum:'+str(i),'same_category_enumeration_member',False)
    result={'queries':queries,'baseline':baseline,'routes':routes,'candidate_pools':pools,'candidates':pools,
        'image_sizes':{},'provenance':{'version':VERSION,'original_dir':str(root),
            'original_final':str(final_path),'original_final_sha256':sha(final_path),
            'checkpoint_sha256':sha(state_path),'checkpoint_queries_sha256':state.get('queries_sha256'),
            'router_version':RULE_VERSION,'historical_candidate_file_used':False,'reference_loaded':False,
            'source_counts':dict(collections.Counter(c['source']for pool in pools.values()for c in pool)),
            'route_counts':dict(collections.Counter(r['route']for r in routes.values())),
            'candidate_total':sum(map(len,pools.values())),
            'candidate_scope':'Raw generation outputs of this original run; not guaranteed equal to the historical routed run.'}}
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--queries',type=Path,required=True)
    p.add_argument('--original-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(argv);result=build_inference(read(a.queries),a.original_dir)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(result['provenance'],ensure_ascii=False));return str(a.output)
if __name__=='__main__':main()
