"""Generate support observations from the current competition image and its own crops."""
from __future__ import annotations
import base64, concurrent.futures, hashlib, io, json, math, os, re, statistics
import threading, time, urllib.request
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
VERSION='fresh_target_only_support_v1'
MODES=('r1_union','r1_full','comp_scale05','r2_box','comp_direct',
       'r2_direct','r4_direct','r2_box2','comp_scale15')
ORIGINS={'native_generation','rgb9_generation','specialist_independent_generation',
         'multimodal_response','depth_metric_selected','same_category_enumeration_member'}

def get(c,n,d=None):return c.get(n,d)if isinstance(c,dict)else getattr(c,n,d)
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(t,p)
def valid(b):
    return isinstance(b,(list,tuple))and len(b)==4 and all(type(x)in(int,float)and math.isfinite(x)for x in b)and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1
def iou(a,b):
    t=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return t/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-t)
def family(s):
    if s in('a_full','d_full','scene_a_full'):return s
    if s.startswith('rgb9:'):return 'rgb9:'+s.split(':',1)[1].split('_')[0]
    return s.split(':')[0]
def resolve(root,rel):
    p=Path(rel);r=Path(root)
    for x in (p if p.is_absolute()else r/p,r/'Images'/p,r/str(rel).replace('\\','/').removeprefix('Images/')):
        if x.is_file():return x
    raise FileNotFoundError('Current visible image missing: '+str(rel))

def plan_se_generation(baseline,inference,config):
    ordinary=[];weak=[];parts=[]
    for key in inference['queries']:
        cs=[x for x in inference['candidate_pools'].get(key,[])if valid(x.get('bbox'))and x.get('origin')in ORIGINS]
        route=inference['routes'].get(key,{}).get('route')
        if len(cs)<2:continue
        if route=='part_p2':parts.append(key)
        if route!='ordinary':continue
        ordinary.append(key)
        fam={family(c.get('source')or'')for c in cs if iou(c['bbox'],baseline[key]['bbox'])>.7}
        mean=statistics.mean(iou(cs[i]['bbox'],cs[j]['bbox'])for i in range(len(cs))for j in range(i+1,len(cs)))
        if len(fam)<=1 or mean<.5:weak.append(key)
    limit=int(get(config,'se_max_per_family',0))
    if limit<0:raise ValueError('se_max_per_family must be nonnegative')
    def choose(keys,tag):
        ordered=sorted(keys,key=lambda k:(hashlib.sha256((tag+'|'+k).encode()).hexdigest(),k))
        return ordered[:limit]if limit else ordered
    r1=choose(ordinary,'fresh_r1');r2=choose(weak,'fresh_r2');r4=choose(parts or weak,'fresh_r4');comp=choose(ordinary,'fresh_comp')
    cohorts={'r1_union':r1,'r1_full':r1,'r2_point':r2,'r2_direct':r2,'r2_box':r2,'r2_box2':r2,
             'r4_direct':r4,'comp_direct':comp,'comp_scale05':comp,'comp_scale15':comp}
    return {'version':VERSION,'cohorts':cohorts,'jobs_by_mode':{m:len(k)for m,k in cohorts.items()},
        'maximum_requests_before_failed_dependencies':sum(map(len,cohorts.values())),
        'ready':True,
        'hash_cap_per_family':limit,'historical_reference_cohort_gate_removed':True,
        'historical_wrong_right_sampling_removed':True,'historical_scope_bit_exact':False,
        'prompts_sha256':filehash(HERE/'FRESH_SE_PROMPTS.json')}

def _last_object(text):
    decoder=json.JSONDecoder();found=[]
    for m in re.finditer(r'[\{\[]',text or''):
        try:
            x,_=decoder.raw_decode(text[m.start():])
            if isinstance(x,dict):found.append(x)
            elif isinstance(x,list):found.extend(v for v in x if isinstance(v,dict))
        except ValueError:pass
    suitable=[x for x in found if any(k in x for k in('bbox_2d','bbox','keep','outside','absent','point'))]
    return suitable[-1]if suitable else None
def _norm_box(p):
    b=(p or{}).get('bbox_2d')or(p or{}).get('bbox')
    if not isinstance(b,list)or len(b)!=4:return None
    try:
        if any(isinstance(x,bool)for x in b):return None
        raw=[float(x)/1000 for x in b]
        if any(not math.isfinite(x)for x in raw):return None
        b=[max(0,min(1,x))for x in raw]
    except (ValueError,TypeError,OverflowError):return None
    return b if valid(b)else None
def _marked(im,boxes,labels,colors):
    from PIL import ImageDraw
    out=im.copy();d=ImageDraw.Draw(out);w,h=out.size;line=max(2,round(min(w,h)/250))
    for b,label,color in zip(boxes,labels,colors):
        d.rectangle([b[0]*w,b[1]*h,b[2]*w,b[3]*h],outline=color,width=line)
        d.text((b[0]*w+3,b[1]*h+3),label,fill=color)
    return out
def _crop(im,roi,minimum=16,upscale=False):
    from PIL import Image
    w,h=im.size;x1=max(0,round(roi[0]*w));y1=max(0,round(roi[1]*h));x2=min(w,round(roi[2]*w));y2=min(h,round(roi[3]*h))
    if x2-x1<minimum or y2-y1<minimum:return None
    out=im.crop((x1,y1,x2,y2));cw,ch=out.size
    if upscale and max(out.size)<768:
        scale=min(3,768/max(out.size));out=out.resize((int(cw*scale),int(ch*scale)),Image.Resampling.LANCZOS)
    return out,x1,y1,cw,ch

def run_generation(baseline,inference,output_dir,config,context):
    from PIL import Image
    plan=plan_se_generation(baseline,inference,config)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    prompts=json.loads((HERE/'FRESH_SE_PROMPTS.json').read_text(encoding='utf8'))['prompts']
    names={'r1_union':'R1_UNION','r1_full':'R1_FULL','r2_point':'R2_POINT','r2_box':'R2_BOX','r2_box2':'R2_BOX2',
        'r2_direct':'R2_DIRECT','r4_direct':'R4_DIRECT','comp_direct':'PROMPT_DIRECT',
        'comp_scale05':'PROMPT_DIRECT','comp_scale15':'PROMPT_DIRECT'}
    injected=callable(get(config,'se_request'))
    identity=digest({'context':context,'plan':plan,'prompt_file':plan['prompts_sha256'],'code':filehash(__file__),
        'transport':'injected_test_transport'if injected else'actual_api',
        'test_transport_identity':get(config,'se_test_transport_identity','unspecified')if injected else None,
        'contract':{'jpeg_quality':95,'max_tokens':8192,'top_p':.9,'seed':7,'thinking':False,'logprobs':True,'top_logprobs':1}})
    cp=out/'checkpoint.json';records={}
    if cp.exists():
        saved=json.loads(cp.read_text(encoding='utf8'))
        if saved.get('signature')!=identity:raise ValueError('Support checkpoint belongs to different current inputs/configuration; select a new output directory')
        records=saved.get('records',{})
    lock=threading.RLock();counts={'api':0,'test':0};root=get(config,'image_root')
    if root is None:raise ValueError('SE generation requires image_root')
    terminal={'success','kept','absent','outside','point','no_point','no_crop','no_region'}
    def call(images,prompt,rec):
        enc=[]
        for im in images:
            buf=io.BytesIO();im.save(buf,format='JPEG',quality=95);enc.append('data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode())
        body={'model':get(config,'model','qwen3.8-27b-fp8'),'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':x}}for x in enc]+[{'type':'text','text':prompt}]}],
            'max_tokens':8192,'temperature':0.,'top_p':.9,'seed':7,'logprobs':True,'top_logprobs':1,'chat_template_kwargs':{'enable_thinking':False}}
        started=time.monotonic();transport=get(config,'se_request')
        with lock:counts['test'if callable(transport)else'api']+=1
        attempt={'max_tokens':8192,'input_image_sizes':[list(x.size)for x in images],
            'sent_jpeg_sha256':[hashlib.sha256(base64.b64decode(x.split(',',1)[1])).hexdigest()for x in enc],
            'simulated_transport':callable(transport)}
        try:
            if callable(transport):response=transport(images,prompt,body)
            else:
                req=urllib.request.Request(get(config,'api_base','http://127.0.0.1:6008/v1').rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+os.environ.get(get(config,'api_key_env','QWEN_API_KEY'),'EMPTY')})
                with urllib.request.urlopen(req,timeout=float(get(config,'timeout',300)))as stream:response=json.load(stream)
            choice=(response.get('choices')or[{}])[0];text=choice.get('message',{}).get('content')or''
            attempt.update(api_ok=True,finish_reason=choice.get('finish_reason'),raw_content=text[:4000],usage=response.get('usage'))
            return _last_object(text)
        except Exception as error:
            attempt.update(api_ok=False,error=type(error).__name__+': '+str(error)[:500])
            raise
        finally:
            attempt['seconds']=round(time.monotonic()-started,3)
            rec['attempts'].append(attempt)
            with lock:
                with(out/'request_ledger.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps({'job':rec['id'],**attempt},ensure_ascii=False)+'\n')
    def one(mode,key):
        identifier=mode+'|'+key
        previous=records.get(identifier)
        dependency_recovered=(mode in('r2_box','r2_box2')and previous and previous.get('status')=='no_point'
            and records.get('r2_point|'+key,{}).get('point'))
        if previous and not dependency_recovered and(previous.get('status')in terminal or(previous.get('status')=='failed'and not get(config,'retry_failed',False))):return previous
        rec={'id':identifier,'mode':mode,'key':key,'status':'failed','attempts':[],
            'previous_attempts':list((previous or{}).get('previous_attempts',[]))+list((previous or{}).get('attempts',[])),
            'provenance':{'source_run':'fresh_se','source_record_index':sorted(inference['queries']).index(key),'context_signature':identity}}
        try:
            item=inference['queries'][key];im=Image.open(resolve(root,item['visible'])).convert('RGB');w,h=im.size
            prompt=prompts[names[mode]].format(query=item['query']);old=baseline[key]['bbox'];images=[im];mapping=None
            if mode=='r1_full':images=[im,_marked(im,[old],['1'],[(255,0,0)])]
            elif mode=='r1_union':
                boxes=[r['bbox']for r in inference['candidate_pools'].get(key,[])if valid(r.get('bbox'))]
                if not boxes:rec['status']='no_region';return rec
                u=[min(b[0]for b in boxes),min(b[1]for b in boxes),max(b[2]for b in boxes),max(b[3]for b in boxes)];cx=(u[0]+u[2])/2;cy=(u[1]+u[3])/2;hw=max(.001,(u[2]-u[0])*1.2/2);hh=max(.001,(u[3]-u[1])*1.2/2)
                roi=[max(0,cx-hw),max(0,cy-hh),min(1,cx+hw),min(1,cy+hh)];mapping=_crop(im,roi)
                if mapping is None:rec['status']='no_crop';return rec
                crop,x,y,cw,ch=mapping;bc=[max(0,min(1,(old[i]*(w if i%2==0 else h)-(x if i%2==0 else y))/(cw if i%2==0 else ch)))for i in range(4)]
                images=[_marked(im,[roi],['search'],[(255,140,0)]),_marked(crop,[bc],['1'],[(255,0,0)])];rec['roi']=roi
            elif mode in('r2_box','r2_box2'):
                point=records.get('r2_point|'+key,{}).get('point')
                if not point:rec['status']='no_point';return rec
                hw=hh=.175
                if mode=='r2_box2':
                    bs=[r['bbox']for r in inference['candidate_pools'].get(key,[])if valid(r.get('bbox'))];ws=sorted(b[2]-b[0]for b in bs);hs=sorted(b[3]-b[1]for b in bs)
                    hw=max(.08,min(.45,(ws[len(ws)//2] if ws else .1)*2.5));hh=max(.08,min(.45,(hs[len(hs)//2] if hs else .1)*2.5))
                roi=[max(0,point[0]-hw),max(0,point[1]-hh),min(1,point[0]+hw),min(1,point[1]+hh)];mapping=_crop(im,roi,8 if mode=='r2_box2' else 16,mode=='r2_box2')
                if mapping is None:rec['status']='no_crop';return rec
                images=[_marked(im,[roi],['crop'],[(255,140,0)]),mapping[0]];rec['roi']=roi
            elif mode in('comp_scale05','comp_scale15'):
                factor=.5 if mode=='comp_scale05' else 1.5;images=[im.resize((max(32,int(w*factor)),max(32,int(h*factor))),Image.Resampling.LANCZOS)];rec['scale_factor']=factor
            parsed=call(images,prompt,rec)
            if mode=='r2_point':
                point=(parsed or{}).get('point')
                if isinstance(point,list)and len(point)==2:
                    point=[float(v)/1000 for v in point]
                    if all(math.isfinite(v)and 0<=v<=1 for v in point):rec.update(status='point',point=[round(v,4)for v in point])
                elif isinstance(parsed,dict)and point is None:rec['status']='absent'
            elif(parsed or{}).get('keep')is True:rec.update(status='kept',bbox=list(old))
            elif(parsed or{}).get('outside')is True:rec['status']='outside'
            elif(parsed or{}).get('absent')is True:rec['status']='absent'
            else:
                b=_norm_box(parsed)
                if b:
                    if mapping:
                        _,x,y,cw,ch=mapping;b=[(b[0]*cw+x)/w,(b[1]*ch+y)/h,(b[2]*cw+x)/w,(b[3]*ch+y)/h]
                    b=[round(max(0,min(1,v)),6)for v in b]
                    if valid(b):rec.update(status='success',bbox=b)
            if rec['status']=='failed'and not rec.get('reason'):rec['reason']='response_missing_valid_target_or_declared_abstention'
        except Exception as e:rec['reason']=type(e).__name__+': '+str(e)[:500]
        finally:
            with lock:records[identifier]=rec;atomic(cp,{'signature':identity,'records':records})
        return rec
    workers=int(get(config,'workers',8))
    if workers<1:raise ValueError('workers must be positive')
    first=[(m,k)for m,keys in plan['cohorts'].items()if m not in('r2_box','r2_box2')for k in keys]
    second=[(m,k)for m in('r2_box','r2_box2')for k in plan['cohorts'][m]]
    for phase,jobs in enumerate((first,second),1):
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers)as pool:
            futures=[pool.submit(one,m,k)for m,k in jobs]
            for i,f in enumerate(concurrent.futures.as_completed(futures),1):
                f.result()
                if i%100==0 or i==len(jobs):print('[fresh SE]',phase,i,'/',len(jobs),flush=True)
    requested={m+'|'+k for m,keys in plan['cohorts'].items()for k in keys}
    selected=[records[k]for k in sorted(requested)if records[k]['mode']in MODES]
    audit={'version':VERSION,'complete':all(k in records for k in requested),'context':context,'signature':identity,
        'modes_attempted':list(MODES),'plan':plan,'model_api_calls':counts['api'],'simulated_transport_calls':counts['test'],
        'status_counts':dict(Counter(r['status']for r in selected)),
        'completed_with_failed_observations':any(r['status']=='failed'for r in selected),'reference_loaded':False,
        'historical_reference_cohort_gate_removed':True,'historical_wrong_right_sampling_removed':True,
        'new_model_responses_generated_or_signature_matched_cached':True,'historical_observation_payload_used':False}
    atomic(out/'00_SE_GENERATION_AUDIT.json',audit)
    return selected,audit
