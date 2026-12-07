"""Reference-free risk triage; a flag means inspect, never 'this answer is wrong'."""
import math
import re

VERSION='visual_error_risk_rules_v2_family_cluster'
ORD=re.compile(r'\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|leftmost|rightmost|topmost|bottommost)\b|\bfrom\s+(?:left|right|top|bottom)\b',re.I)
QUAL=re.compile(r'\b(?:under|behind|inside|within|beneath|between|among|wearing|lying|standing|walking|white|yellow|black|gray|grey|thin|thick|large|small|painted|wrapped)\b|\b(?:left|right)\s+(?:side\s+)?of\b',re.I)
ANCHOR=re.compile(r'\b(?:closest|nearest|farthest|furthest)\s+(?:to|from)\b|\b(?:left|right)\s+(?:side\s+)?of\b|\b(?:attached|held|holding|touching|touched|leaning)\b|\bnext\s+to\b',re.I)
CAMERA=re.compile(r'\b(?:camera|lens|viewer|observer)\b',re.I)
PART=re.compile(r'\b(?:head|face|mouth|beak|nose|tail|wing|wings|hand|hands|foot|feet|leg|legs|horn|horns|hump|eye|ear|paw|fin|claw|hoof|antler|handle|lid|cover|license plate)\b',re.I)
OCCLUSION=re.compile(r'\b(?:occluded|obscured|blocked|partially visible|partly visible|partially hidden|partly hidden)\b|\bbehind\b',re.I)
HEAD_STOP=re.compile(r'\b(?:that|which|who|with|wearing|held|holding|touched|touching|standing|walking|riding|sitting|near|next to|behind|in front of|attached|closest|nearest|farthest|furthest)\b',re.I)
COUNT_HEAD=re.compile(r'\b(?:two|three|four|five|both|pair of)\b',re.I)
ORDNUM={'first':1,'second':2,'third':3,'fourth':4,'fifth':5,'sixth':6,'seventh':7,'eighth':8,'ninth':9,'tenth':10}

def valid(b):
    return isinstance(b,(list,tuple))and len(b)==4 and all(isinstance(v,(int,float))and math.isfinite(v)for v in b)and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1
def area(b):return(b[2]-b[0])*(b[3]-b[1])
def inter(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def iou(a,b):
    s=inter(a,b);return s/(area(a)+area(b)-s) if valid(a)and valid(b)else 0
def contain(a,b):return inter(a,b)/min(area(a),area(b))
def head_text(query):return HEAD_STOP.split(query,maxsplit=1)[0].strip()
def requests_part(query):
    # 'car touched by the right hand' is not a requested hand.
    prefix=head_text(query)
    prefix=re.sub(r'\b(?:hand\s+(?:cart|trolley)|foot\s*bridge|head\s*light)\b',' compound_object ',prefix,flags=re.I)
    return bool(PART.search(prefix))
def requests_group(query):return bool(COUNT_HEAD.search(head_text(query)))
def pool(row):return [r for r in row.get('candidates',[])if r.get('status')=='success'and valid(r.get('bbox'))]
def nonnested_alternatives(row):
    current=row['bbox']
    return [r for r in pool(row)if iou(current,r['bbox'])<.5 and contain(current,r['bbox'])<.8]
def scope_alternatives(row):
    current=row['bbox']
    return [r for r in pool(row)if contain(current,r['bbox'])>=.8 and max(area(current),area(r['bbox']))/min(area(current),area(r['bbox']))>=1.5]
def boundary_alternatives(row):
    return [r for r in pool(row)if .3<=iou(row['bbox'],r['bbox'])<.9 and contain(row['bbox'],r['bbox'])>=.7]
def natives(row):return [r['bbox']for r in pool(row)if r['source']in('a_full','d_full','scene_a_full')]
def consensus(row):
    boxes=natives(row)
    return len(boxes)==3 and all(iou(a,b)>.7 for n,a in enumerate(boxes)for b in boxes[n+1:])
def short_edge(row):
    w,h=row['image_size'];b=row['bbox']
    return min((b[2]-b[0])*w,(b[3]-b[1])*h)
def ordinary(row):return row['route'] not in ('ir','depth','ir_depth')
def support_families(row,box):return {c.get('family',c['source'])for c in pool(row)if iou(box,c['bbox'])>.7}
def refinement_tags(row):
    tags=[];rules=row.get('rules',[]);scope=scope_alternatives(row);alt=nonnested_alternatives(row)
    strong_scope=[c for c in scope if len(support_families(row,c['bbox']))>=2]
    if 'assembly_boundary'in rules:
        if any(area(c['bbox'])>area(row['bbox'])for c in strong_scope):tags.append('assembly_missing_supported')
        if any(area(c['bbox'])<area(row['bbox'])for c in strong_scope):tags.append('assembly_extra_supported')
    if 'thin_precision'in rules and short_edge(row)<=8:tags.append('thin_short_edge_8px')
    if 'counted_group'in rules and(scope or alt):tags.append('counted_group_actual_disagreement')
    if 'consensus_semantic'in rules and(scope or alt):tags.append('consensus_semantic_with_extra_disagreement')
    if 'unsupported_current'in rules:tags.append('unsupported_current')
    cf=row.get('candidate_structure',{})
    if 'cluster_alternatives'in rules and cf.get('n_instance_alt_clusters',0)>=2:tags.append('cluster_distinct_locations')
    return tags

def flags(row):
    q=row['query'];p=row['bbox'];alt=nonnested_alternatives(row);scope=scope_alternatives(row);boundary=boundary_alternatives(row)
    ordinal=bool(ORD.search(q));part=requests_part(q)or row['route']=='part_p2';group=requests_group(q)
    result=[]
    if ordinary(row)and ordinal and QUAL.search(q)and alt:result.append('rank_scope')
    if ordinary(row)and ANCHOR.search(q)and not CAMERA.search(q)and alt:result.append('anchor_binding')
    if ordinary(row)and part and scope:result.append('part_boundary')
    if ordinary(row)and not part and not group and scope:result.append('assembly_boundary')
    if ordinary(row)and OCCLUSION.search(q)and (scope or alt):result.append('occluded_extent')
    if ordinary(row)and group:result.append('counted_group')
    if ordinary(row)and short_edge(row)<=16 and (boundary or part):result.append('thin_precision')
    if ordinary(row)and any(.05<iou(p,r['bbox'])<.7 and contain(p,r['bbox'])<.8 for r in pool(row)):
        result.append('overlap_identity')
    if ordinary(row)and not support_families(row,p)and any(len(support_families(row,c['bbox']))>=2 for c in alt):
        result.append('unsupported_current')
    if ordinary(row)and consensus(row)and (part or (ordinal and QUAL.search(q))):result.append('consensus_semantic')
    if row['route']in('ir','ir_depth')and re.search(r'\b(region|area|spot|surface|signature)\b',q,re.I):
        ir=[r for r in pool(row)if r['source']=='ir_joint']
        if (ir and any(iou(p,r['bbox'])<.7 for r in ir))or scope:result.append('thermal_scope')
    if row['route']in('depth','ir_depth')and ANCHOR.search(q)and not CAMERA.search(q):result.append('depth_anchor')
    # Numerical depth ranking requires valid raw depth and an explicitly declared
    # direction; PREPARE adds the flag only after a robust per-candidate check.
    if row.get('depth_rank_contradiction'):result.append('depth_rank_check')
    if row.get('ordinal_collision_peers'):result.append('ordinal_collision')
    cf=row.get('candidate_structure',{})
    if ordinary(row)and cf.get('n_alt_clusters',0)>=2 and len(cf.get('base_support_families',[]))<=1 and cf.get('alt_family_count',0)>=2:
        result.append('cluster_alternatives')
    return result

def choose_pair(row,rule):
    """One alternative from actual responses, ranked without reference boxes."""
    if rule=='cluster_alternatives':
        from CLUSTER_RULES import choose_cluster_alternative
        return choose_cluster_alternative(row)
    candidates=scope_alternatives(row)if rule in('part_boundary','assembly_boundary','occluded_extent')else boundary_alternatives(row)if rule=='thin_precision'else nonnested_alternatives(row)
    if not candidates:candidates=pool(row)
    filtered=[r for r in candidates if iou(row['bbox'],r['bbox'])<.95]
    if not filtered:return None
    def rank(candidate):
        b=candidate['bbox'];support={r.get('family',r['source'])for r in pool(row)if iou(b,r['bbox'])>.7}
        native=sum(source in support for source in('A','D','SceneA'))
        return(-native,-len(support),-iou(row['bbox'],b),tuple(b),candidate['source'])
    return min(filtered,key=rank)

def ordinal_signature(query):
    matches=list(re.finditer(r'\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b',query,re.I))
    if len(matches)!=1:return None
    m=matches[0];rank=ORDNUM[m.group().lower()]
    normalized=re.sub(r'[^a-z0-9#]+',' ',(query[:m.start()]+' # '+query[m.end():]).lower()).strip()
    return normalized,rank
