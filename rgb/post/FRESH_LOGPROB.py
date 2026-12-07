"""Score image-level candidates with the verifier and apply the frozen score and gap thresholds."""
from __future__ import annotations
import argparse, base64, collections, concurrent.futures, hashlib, io, json
import math, os, time
from pathlib import Path

VERSION='fresh_frozen_logprob_selector_v1'
B,T,G=.10,.25,.25
PROMPT_VERSION='historical_red_rectangle_tightly_cover_yes_no_v1'
RENDER_VERSION='full_resolution_original_jpeg90_rectangle_outside_2px_width2_v1'

def _get(config,name,default=None):
    return config.get(name,default)if isinstance(config,dict)else getattr(config,name,default)
def valid_box(b):
    return isinstance(b,(list,tuple))and len(b)==4 and all(isinstance(x,(int,float))and not isinstance(x,bool)and math.isfinite(x)for x in b)and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1
def iou(a,b):
    t=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return t/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-t)
def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(tmp,path)
def prompt(query):
    return ('This image has exactly one red rectangle. Does the red rectangle tightly '
            'cover the object or object part described by the following expression? '
            f'Expression: "{query}" Answer only YES or NO.')

def build_jobs(baseline,inference):
    """Exactly preserve the historical candidate cap/dedup/disagreement gate."""
    queries=inference['queries'];raw_pools=inference.get('candidate_pools',inference.get('candidates',{}))
    if set(queries)!=set(baseline):raise ValueError('Logprob baseline/query key mismatch')
    jobs=[]
    for key,q in queries.items():
        row=baseline[key];b=row.get('bbox')
        if not valid_box(b):raise ValueError('Invalid logprob baseline bbox: '+key)
        if any(row.get(f,'')!=q.get(f,'')for f in ['visible','infrared','depth','query']):
            raise ValueError('Logprob baseline query identity mismatch: '+key)
        pool=[list(b)]
        for c in raw_pools.get(key,[]):
            if len(pool)>=6:break
            cb=c.get('bbox')
            if c.get('status')=='success'and valid_box(cb)and all(iou(cb,x)<.98 for x in pool):pool.append(list(cb))
        if any(iou(x,b)<.7 for x in pool[1:]):
            jobs.append({'key':key,'query':q['query'],'visible':q['visible'],'baseline':list(b),'candidates':pool})
    return jobs

def parse_score(choice):
    """Read the first generated token's YES/NO alternatives, without guessing."""
    content=(choice.get('logprobs')or{}).get('content')or[]
    if not content:raise ValueError('Missing first-token logprobs')
    tops=content[0].get('top_logprobs')or[]
    logs={'YES':[],'NO':[]}
    for t in tops:
        token=str(t.get('token','')).strip().upper()
        if token in logs:
            lp=float(t['logprob'])
            if math.isfinite(lp):logs[token].append(lp)
    if not logs['YES']or not logs['NO']:raise ValueError('Both YES and NO token masses are required')
    def logsumexp(values):
        m=max(values);return m+math.log(sum(math.exp(x-m)for x in values))
    ly,ln=logsumexp(logs['YES']),logsumexp(logs['NO']);L=ly-ln
    p=1/(1+math.exp(-L))if L>=0 else math.exp(L)/(1+math.exp(L))
    return {'p_yes':p,'yes_mass':math.exp(ly),'no_mass':math.exp(ln),'L':L,
            'answer':content[0].get('token'),'top':tops}

def _render_and_request(image_path,bbox,query,config):
    # Imported only for an actual uncached API request; offline selector replay
    # and candidate construction use the standard library alone.
    from PIL import Image,ImageDraw
    import requests
    with Image.open(image_path)as original:im=original.convert('RGB')
    w,h=im.size;d=ImageDraw.Draw(im);x1,y1,x2,y2=[bbox[0]*w,bbox[1]*h,bbox[2]*w,bbox[3]*h]
    d.rectangle([max(0,x1-2),max(0,y1-2),min(w-1,x2+2),min(h-1,y2+2)],outline=(255,0,0),width=2)
    output=io.BytesIO();im.save(output,format='JPEG',quality=90)
    image_url='data:image/jpeg;base64,'+base64.b64encode(output.getvalue()).decode()
    api_base=str(_get(config,'api_base','http://127.0.0.1:6008/v1')).rstrip('/')
    model=_get(config,'model','qwen3.8-27b-fp8')
    payload={'model':model,'messages':[{'role':'user','content':[
        {'type':'image_url','image_url':{'url':image_url}}, {'type':'text','text':prompt(query)}]}],
        'temperature':0,'max_tokens':2,'logprobs':True,'top_logprobs':15,
        'chat_template_kwargs':{'enable_thinking':False}}
    key=os.environ.get(str(_get(config,'api_key_env','QWEN_API_KEY')),'EMPTY')
    headers={'Authorization':'Bearer '+key}if key else{}
    try:
        response=requests.post(api_base+'/chat/completions',headers=headers,json=payload,
            timeout=(20,float(_get(config,'timeout',300))))
        response.raise_for_status();body=response.json()
        choices=body.get('choices')or[]
        if not choices:raise ValueError('API returned no choices')
        return parse_score(choices[0]),body.get('usage')or{},[w,h]
    except Exception as error:
        error.model_call_made=True
        raise

def _resolve_image(image_root,visible):
    root=Path(image_root).resolve();path=(root/visible).resolve()
    if not path.is_relative_to(root):raise ValueError('visible image path escapes image_root')
    if not path.is_file():raise FileNotFoundError('Missing visible image: '+str(path))
    return path

def _score_one(job,ci,box,config,cache,image_info):
    image_path,image_sha=image_info
    semantics={'version':VERSION,'prompt_version':PROMPT_VERSION,'prompt':prompt(job['query']),
        'render_version':RENDER_VERSION,'key':job['key'],'visible':job['visible'],'image_sha256':image_sha,
        'bbox':box,'api_base':str(_get(config,'api_base','http://127.0.0.1:6008/v1')).rstrip('/'),
        'model':_get(config,'model','qwen3.8-27b-fp8'),
        'model_fingerprint':_get(config,'model_fingerprint',_get(config,'model_revision')),
        'temperature':0,'max_tokens':2,'top_logprobs':15,'thinking':False}
    signature=digest(semantics);fp=cache/(signature+'.json')
    if fp.is_file():
        saved=read(fp)
        if saved.get('signature')==signature and saved.get('status')=='success':
            return job['key'],ci,saved,True,0
    attempts=[];rec={'key':job['key'],'cidx':ci,'bbox':box,'signature':signature,'semantics':semantics}
    tries=max(1,int(_get(config,'score_attempts',1)))
    for attempt in range(1,tries+1):
        started=time.monotonic()
        try:
            score,usage,size=_render_and_request(image_path,box,job['query'],config)
            rec.update({'status':'success','score':score,'usage':usage,'image_size':size})
            attempts.append({'attempt':attempt,'status':'success','model_call_made':True,'seconds':round(time.monotonic()-started,4)})
            break
        except Exception as error:
            # Do not echo request headers/API keys in checkpoint error strings.
            attempts.append({'attempt':attempt,'status':'failed','error_type':type(error).__name__,
                             'model_call_made':bool(getattr(error,'model_call_made',False)),
                             'seconds':round(time.monotonic()-started,4)})
            rec.update({'status':'failed','score':None,'error_type':type(error).__name__})
            if isinstance(error,ValueError):rec['error_reason']=str(error)[:200]
            status=getattr(getattr(error,'response',None),'status_code',None)
            if status is not None:rec['http_status']=status
    rec['attempts']=attempts;atomic(fp,rec)
    return job['key'],ci,rec,False,sum(bool(a['model_call_made'])for a in attempts)

def select_from_scores(baseline,jobs,records):
    """Apply frozen rules on every query; no annotation coverage filter."""
    pred={k:{**v,'bbox':list(v['bbox'])}for k,v in baseline.items()};decisions={};incomplete=[]
    for job in jobs:
        key=job['key'];scored=[]
        for ci,b in enumerate(job['candidates']):
            rec=records.get(key+'|'+str(ci),{});score=rec.get('score')
            if rec.get('status')=='success'and score is not None:
                scored.append({'ci':ci,'bbox':b,'p':float(score['p_yes']),'L':float(score.get('L',0))})
        basec=next((x for x in scored if x['ci']==0),None)
        if basec is None:
            decisions[key]={'adopted':False,'reason':'baseline_score_unavailable_keep'};incomplete.append(key);continue
        expected=len(job['candidates'])if basec['p']<.5 else 1
        if len(scored)<expected:
            incomplete.append(key)
            decisions[key]={'adopted':False,'reason':'alternative_score_unavailable_keep',
                            'scored':len(scored),'expected_scores':expected}
            continue
        clusters=[]
        for x in scored:
            for c in clusters:
                if iou(x['bbox'],c['bbox'])>=.7:
                    if x['p']>c['p']:c.update(x)
                    c['members'].append(x['ci']);break
            else:clusters.append({**x,'members':[x['ci']]})
        base_cluster=next((c for c in clusters if 0 in c['members']),basec)
        top=max(clusters,key=lambda c:c['p']);gap=top['p']-basec['p']
        changed_available=top['members']!=base_cluster.get('members',[0])
        use=changed_available and basec['p']<B and top['p']>=T and gap>=G
        if use:pred[key]['bbox']=list(top['bbox'])
        decisions[key]={'adopted':bool(use),'base_p':basec['p'],'top_p':top['p'],'gap':gap,
            'top_ci':top['ci'],'top_members':top['members'],'base_cluster_members':base_cluster.get('members',[0]),
            'clusters':clusters,'scored':len(scored),'expected_scores':expected,
            'reason':'frozen_thresholds_pass'if use else'frozen_thresholds_not_pass_keep'}
    return pred,decisions,sorted(set(incomplete))

def run_stage(baseline,inference,output_dir,config):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);cache=out/'score_cache';cache.mkdir(exist_ok=True)
    jobs=build_jobs(baseline,inference);atomic(out/'JOBS.json',{'version':VERSION,'jobs':jobs})
    infos={};image_errors={}
    for job in jobs:
        if job['visible']in infos or job['visible']in image_errors:continue
        try:
            p=_resolve_image(_get(config,'image_root'),job['visible']);infos[job['visible']]=(p,sha(p))
        except Exception as e:image_errors[job['visible']]=type(e).__name__
    records={};calls=0;hits=0;started=time.monotonic()
    workers=max(1,int(_get(config,'score_workers',4)))
    def phase(tasks):
        nonlocal calls,hits
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers)as ex:
            futures=[]
            for job,ci,box in tasks:
                if job['visible']in image_errors:
                    records[job['key']+'|'+str(ci)]={'status':'failed','score':None,'key':job['key'],'cidx':ci,'bbox':box,
                        'error_type':image_errors[job['visible']]};continue
                futures.append(ex.submit(_score_one,job,ci,box,config,cache,infos[job['visible']]))
            for n,f in enumerate(concurrent.futures.as_completed(futures),1):
                key,ci,rec,cached,count=f.result();records[key+'|'+str(ci)]=rec;calls+=count;hits+=int(cached)
                if n%100==0:atomic(out/'checkpoint.json',{'version':VERSION,'records':records})
        atomic(out/'checkpoint.json',{'version':VERSION,'records':records})
    phase([(j,0,j['candidates'][0])for j in jobs])
    low=[j for j in jobs if(records.get(j['key']+'|0',{}).get('score')or{}).get('p_yes',1)<.5]
    phase([(j,ci,b)for j in low for ci,b in enumerate(j['candidates'])if ci>0])
    pred,decisions,incomplete=select_from_scores(baseline,jobs,records)
    audit={'version':VERSION,'rows':len(pred),'eligible_queries':len(jobs),'low_baseline_queries':len(low),
        'thresholds':{'B':B,'T':T,'G':G},'candidate_cap_including_baseline':6,'dedup_iou_lt':.98,
        'disagreement_with_baseline_iou_lt':.7,'cluster_iou_gte':.7,'score_alternatives_when_baseline_p_lt':.5,
        'changed':sum(pred[k]['bbox']!=baseline[k]['bbox']for k in baseline),'actual_model_calls':calls,
        'cache_hits':hits,'score_records':len(records),'failed_records':sum(r.get('status')!='success'for r in records.values()),
        'incomplete_queries':incomplete,'complete':not incomplete,'reference_loaded':False,'parameter_search':False,
        'historical_reference_coverage_mask_used':False,'historical_saved_best_used':False,
        'seconds':round(time.monotonic()-started,3),'model':_get(config,'model','qwen3.8-27b-fp8'),
        'model_fingerprint_provided':bool(_get(config,'model_fingerprint',_get(config,'model_revision'))),
        'image_sha256':{n:h for n,(p,h)in infos.items()},'decisions':decisions,
        'historical_scope_note':'General all-query application, not the historical reference-covered26-adoption export.'}
    atomic(out/'predictions.json',pred);atomic(out/'00_LOGPROB_AUDIT.json',audit)
    return pred,audit

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--inference',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--image-root',type=Path,required=True);p.add_argument('--api-base',default='http://127.0.0.1:6008/v1')
    p.add_argument('--model',default='qwen3.8-27b-fp8');p.add_argument('--api-key-env',default='QWEN_API_KEY')
    p.add_argument('--score-workers',type=int,default=4);p.add_argument('--timeout',type=float,default=300)
    a=p.parse_args(argv);pred,audit=run_stage(read(a.baseline),read(a.inference),a.output_dir,a)
    print(json.dumps({k:v for k,v in audit.items()if k not in ['decisions','image_sha256','incomplete_queries']},ensure_ascii=False))
    return str(a.output_dir/'predictions.json')
if __name__=='__main__':main()
