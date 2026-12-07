"""Existing task semantics with a tool-aware outer review instruction."""
import json


VERSION = 'v32_candidate_evidence_review_retry_v1'
SYSTEM = '''You review a visual grounding result using the original image and recorded candidates.
Use tools to inspect the particular evidence that is missing. All observations and historical
model explanations are fallible. Establish visible facts yourself before relying on a historical
explanation. Candidate counts and repeated model votes are not counts of physical objects.

The original full image uses independently normalized 0-1000 xyxy coordinates. Inspect_Region
always crops that original image and returns its exact original-image mapping. Returned crops
are lossless PNG. Identify objects using the whole scene before examining a local part. Do not
count from a crop that omits potential members. Each task's same-image context contains query
TEXT only and supplies no answers. Use available tool schemas only. Upstream model histories
can be retrieved with Read_History. Images and geometry can be requested with Inspect_Region,
View_Candidates, Compare_Boxes and Sort_Observed_Members.

Keep the input result when evidence remains unclear. Switch or generate a box only after
identifying a specific visible contradiction in the current result and visible support for
the replacement. BOTH descriptions can refer to the same object or overlapping region.
One targeted correction is sufficient; recheck its decisive condition before adopting it.

When finished, put one JSON object in <answer>...</answer> with this schema:
{"decision":"keep|switch","candidate_id":null,"bbox_2d":null,
 "observations":["short directly visible fact"],"contradiction":"specific contradiction or empty",
 "decisive_condition":"query condition checked","uncertainty":"unresolved evidence or empty",
 "evidence":null}.
For switch, candidate_id must be an existing candidate ID and evidence must follow the
case-specific schema. For keep, leave candidate_id, bbox_2d and evidence null.
Before switching, use View_Candidates with BOTH the current and proposed IDs in the same
call on the original RGB image. Check that the visible object or region actually matches
the ID in your final response. If essential evidence is unresolved, keep.
Do not output coordinates in crop space. Do not apply padding, scaling or width shrinkage.
Each input image has an explicit modality label. All candidate and final boxes are in the
VISIBLE RGB image. Infrared and depth images are auxiliary evidence and are NOT assumed to
be pixel-registered to RGB. Equal image dimensions do not prove alignment. Inspect crops in
the requested modality's own coordinates and then locate the supported target in the RGB
scene. Do not copy a bright thermal blob or depth-image rectangle directly into the RGB box.
Do not infer heat or depth from RGB appearance, or infer a metric distance from brightness
without a verified depth convention. If the required modality does not resolve the condition,
report uncertainty and keep the current result. Never silently substitute RGB for a missing
required modality. Inspect_Modality can reopen a supplied full original modality.

Use native tool calls for intermediate actions; use the final answer only after inspection.
Call at most ONE tool in each assistant message. The review has a bounded turn budget:
prioritize the missing decisive evidence, then return the final decision without unnecessary
repeated views. When the final review turn is announced, use the available observations and
return a keep decision with uncertainty if a correction cannot be verified.
Inspect_Region, View_Candidates and Inspect_Modality supply visual observations. A geometry
calculation or reading a historical opinion is not an independent visual verification.
'''


def semantic_notes(task):
    tags = set(task.get('check_tags', task.get('groups', [])))
    notes = []
    if 'extent_part' in tags:
        notes.append('First find the parent object that matches the identifying conditions. '
                     'Then find the requested component, surface mark, or region on that object. '
                     'Determine whether the target is a whole object, part, detail, or visible region. '
                     'Check both omitted target portions and included unrelated portions.')
    if 'instance_disagreement' in tags:
        notes.append('Check the actual target category, color, clothing, action, orientation, '
                     'material and anchor conditions. Observe only the distinguishing properties '
                     'needed by the query. Distinguish visible evidence from inferred intention.')
    if 'conflict_changes' in tags:
        notes.append('Read the related query texts. Determine whether they truly require different '
                     'objects before splitting coincident boxes. Establish which object each '
                     'description visibly refers to; overlap alone is not a contradiction.')
    if 'ordinal_disagreement' in tags:
        notes.append('Identify the exact class and qualifiers being ranked. Count real matching '
                     'objects in the full image from the specified side, including small, occluded '
                     'and edge-cropped instances. Rank a parent or anchor before locating its '
                     'requested part. Candidate labels do not represent counted objects. '
                     'Build an observed member list before using Sort_Observed_Members. '
                     'Any unresolved member that changes the requested rank makes it uncertain.')
    if 'relation_disagreement' in tags:
        notes.append('Separate the requested target from its anchor. Find the SAME anchor for '
                     'all comparisons. Check the requested direction or contact on the original '
                     'scene. Nearby is not the same as touching or holding. A single image may '
                     'leave physical distance uncertain. Preserve that uncertainty.')
    if 'plural_group' in tags:
        notes.append('Determine whether the target is one entity, all requested members, or a '
                     'group defined by an explicit count. Inspect the full scene for every member '
                     'and then return one RGB box enclosing exactly that group. Repeated boxes '
                     'are repeated observations, not additional members. A pair of glasses, a '
                     'two-door car, or a support structure does not by itself imply several targets.')
    if 'thermal_scope' in tags:
        notes.append('Read the supplied infrared image as auxiliary evidence. Distinguish a thermal '
                     'region from an entire object and match its identity back to the RGB image. '
                     'Do not replace a thermal interpretation with an RGB category guess. If the '
                     'cross-image identity or region correspondence is unclear, keep the result.')
    if 'depth_relation' in tags:
        notes.append('Use the supplied depth input only with an explicit usable depth convention. '
                     'Separate camera-nearest/farthest from nearest-to-another-object relations. '
                     'A smaller screen distance is not physical distance. Verify the corresponding '
                     'RGB object before changing its RGB box; keep when the depth evidence is ambiguous.')
    return '\n'.join(notes)


def question(task, candidates, current_id):
    public = [{k: row[k] for k in ('id', 'bbox_2d')}
              for row in candidates]
    context = task.get('same_image_queries', [])
    arm = task.get('retry_arm')
    if arm == 'extent':
        protocol = """SAME TARGET EXTENT ONLY.
Verify that both candidates depict the same object, host or explicit group. The current
box must visibly omit a required part/member or include unrelated material. Point to the
omitted/unrelated pixels in a tight original RGB region_2d, and check that every changed
edge has support. A gap between the two members is allowed in their joint rectangle.
Never change instance in this arm. Use only preselected alternatives.
For a switch set evidence to {"kind":"extent","current":"incomplete" or "overbroad",
"selected":"satisfies","same_entity":true,"region_2d":[x1,y1,x2,y2]}."""
    elif arm == 'switch':
        protocol = """VERIFIED INSTANCE SWITCH ONLY.
Keep if the current candidate satisfies the query. Identify the target category, qualifiers
and required relationship or anchor; verify the current candidate fails a specific condition
and the replacement satisfies all conditions.
For an explicit horizontal ordinal, enumerate the visible entities ACROSS the original image.
Record all qualifying and rank-relevant uncertain members, including small or partial ones.
Mark actual entities, not duplicate boxes. Include the current and the selected entity. Use
their verified candidate IDs; use null for an entity without a matching candidate.
For each member give its observed full RGB bbox and qualifies: "yes", "no" or "uncertain".
The program sorts candidates by the original query's direction and checks uncertain members.
For a switch set evidence to {"kind":"instance","current":"fails","selected":"satisfies",
"same_entity":false,"region_2d":[x1,y1,x2,y2],
"members":[{"candidate_id":"C1","bbox_2d":[x1,y1,x2,y2],"qualifies":"yes"}]}.
On a non-ordinal, members can be empty. region_2d must point to the selected object's visual
evidence in its RGB box and outside the current box. Never switch based on salience alone."""
    else:
        protocol = 'Interface probe. Preserve the input.'
    alternatives = task.get('retry_candidate_ids')
    return (f'TARGET QUERY\n{task["query"]}\n\n'
            f'CURRENT RESULT ID\n{current_id}\n\n'
            f'CANDIDATES IN ORIGINAL IMAGE 0-1000 XYXY\n{json.dumps(public, ensure_ascii=False)}\n\n'
            f'SAME-IMAGE QUERY TEXTS\n{json.dumps(context, ensure_ascii=False)}\n\n'
            f'REQUIRED IMAGE MODALITIES\n{json.dumps(task.get("required_modalities", ["visible"]))}\n'
            'Final coordinate space: VISIBLE RGB image, independently normalized 0-1000 xyxy.\n\n'
            f'TASK-SPECIFIC CHECKS\n{semantic_notes(task)}\n\n'
            f'ALLOWED REPLACEMENT IDS\n{json.dumps(alternatives)}\n\n'
            f'REVIEW RULE\n{protocol}\n\n'
            'Use an appropriate observation tool when the whole image does not resolve the '
            'decisive condition. Preserve the current result if you cannot verify a correction.')
