import re
from .camera_reference import EYE, IMPLICIT_VIEWPOINT


ALLOWED = {"whole_camera", "whole_with_part_cue", "whole_with_relation", "camera_ordinal"}


_UNITS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth"
).split()
ORDINAL = {word: n for n, word in enumerate(_UNITS, 1)}
for tens, decade in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2):
    ORDINAL[decade[:-1] + "ieth"] = tens * 10
    for n, word in enumerate(_UNITS[:9], 1):
        ORDINAL[decade + "-" + word] = tens * 10 + n
ORD_WORD = r"\b(" + "|".join(word.replace("-", "[ -]") for word in ORDINAL) + r"|[1-9]\d*(?:st|nd|rd|th))\b"


def ordinal_number(word):
    if word[0].isdigit():
        return int(word[:-2])
    return ORDINAL[word.replace(" ", "-")]


DEPTH = r"(?:nearest|closest|farthest|furthest|nearer|closer|further(?: away)?|farther)"


MODIFIER = re.compile(
    r"\b(?:of|on|at|under|in|by|beside|to|above|behind|among|with|without|from|for|near|that|who|which|"
    r"closest|nearest|farthest|furthest|farther|nearer|stands?|standing|sits?|sitting|walking|"
    r"stationed|situated|positioned|located|parked|appearing|visible|extending|supporting|"
    r"wearing|bending|lowering|pushing|carrying|holding|floating|riding|swimming|being|"
    r"carried|held|attached|lowered by|tucked|mounted|carved|painted|shaped|grows?)\b|,"
)


PART = re.compile(
    r"\b(?:foot|feet|legs?|ears?|hands?|arms?|face|tail|taillight|rearview mirror|wheel|nose|head|back|surface|"
    r"roof|handle|chassis|corner|branch|leaf|bud|flower|bloom|part|section|patch|area|line of text|"
    r"character|icon|text|mark|figure on|chair back|bench seat|support stone|tree trunk|trunk|trunck|"
    r"striped metal barrier arm|protrusion|rod|crossbar|bar|vent|column head|backrest|"
    r"sidewall|door panel|tread|paw|hoof|claw)\b"
)


BODY_CUE = re.compile(
    r"\b(?:head|neck|back|butt|tail|beak|antlers|legs?|feet|hands?|wings?|propellers?|"
    r"trunk|branches|fronds|leaves|bark|eyes?|surface|body|front|wheels?)\b"
)


RELATION = re.compile(
    r"\b(?:held|holding|carried|carrying|wearing|worn|riding|pushed|pushing|touch(?:ed|ing)|"
    r"adjusted|manipulated|next to|beside|interacting|surrounded|in front of|directly behind|"
    r"tucked under|beneath|leaning over|standing on|sitting on|placed on|positioned under|"
    r"near the|supporting|under the|being pushed)\b"
)


NAMED = re.compile(
    r"\b(?:nearest|closest|furthest|farthest)\s+(?:to|from)\s+(?:the |a |an )?(?!"
    + EYE
    + r"\b)(?!(?:the|a|an)\b)(?:[a-z]+\s+){0,2}[a-z]+\b"
)


REASONS = {
    "whole_camera": "题目对单个整物按相机远近比较。",
    "whole_with_part_cue": "部位、姿态或局部特征限定整物身份，输出范围仍是整物。",
    "whole_with_relation": "可见关系或属性用于辨别整物，再比较符合条件的同类对象。",
    "camera_ordinal": "对同类单体按到相机的距离排序，输出所要求名次的单个对象。",
    "part_or_region": "输出目标是部位、表面标记、局部范围或宿主上的构件。",
    "host_condition": "距离条件限定的是宿主或参照物，最终目标是它关联的另一对象。",
    "image_ordinal": "题面还要求按图像左右、上下次序或极端位置选框。",
    "group_or_subset": "需要群体总框，或从一个由数量限定的子集再作选择。",
    "named_reference": "显式比较到另一具名对象的距离，需要单独定位该参照物。",
    "thermal_condition": "题面使用热成像、热辐射或冷热条件，需要红外证据。",
    "compound_or_unclear": "存在多个竞争条件或修饰关系有歧义，单一候选的相机深度难以裁决。",
    "scene_description": "题面给出定性的深度图外观、绝对远近或场景位置，未指定可执行的相机远近比较。",
}


def classify(query):
    t = " ".join(query.lower().split()).strip(" .")
    t = re.sub(r"^the target is ", "", t)
    t = re.sub(r"^(?:the |a |an )", "", t)
    t = re.sub(ORD_WORD + r"-(?=closest\b|nearest\b|farthest\b|furthest\b)", r"\1 ", t)
    prefixless = re.sub(r"^(?:" + DEPTH + r")\s+", "", t)
    prefixless = re.sub(r"^" + ORD_WORD + r"\s+(?:(?:" + DEPTH + r")\s+)?", "", prefixless)
    head = MODIFIER.split(prefixless, maxsplit=1)[0].strip()
    nums = list(re.finditer(ORD_WORD, t))
    direct_ordinal = re.search(
        ORD_WORD
        + r"\s+((?:[a-z][\w'-]*\s+){0,5}?)(?:closest|nearest|farthest|furthest)\b",
        t,
    )
    if direct_ordinal and (MODIFIER.search(direct_ordinal[2]) or re.search(r"\b(?:left|right|top|bottom|and|or)\b", direct_ordinal[2])):
        direct_ordinal = None
    sequence = re.search(
        r"\b(?:from (?:near to far|far to near)|counting from the (?:nearest|farthest))\b", t
    )
    compare = re.search(r"\b(?:closest|nearest|furthest|farthest|nearer|closer|farther|further)\b", t)
    metric = IMPLICIT_VIEWPOINT.search(t)
    if not compare and metric:
        compare = metric
    direction = None
    if sequence:
        direction = "farthest" if re.search(r"far to near|from the farthest", sequence[0]) else "nearest"
    elif compare:
        direction = "nearest" if compare[0].split()[0] in {"closest", "nearest", "closer", "nearer", "minimum", "shortest", "smallest", "least"} else "farthest"

    def result(scope, matched, rank=None):
        return dict(
            scope=scope,
            eligible=scope in ALLOWED,
            direction=direction,
            rank=rank,
            reason=REASONS[scope],
            matched_phrase=matched,
            head_phrase=head,
        )

    named = NAMED.search(t)
    if (
        sequence
        and named
        and re.search(r"\b(?:nearest to the farthest|farthest to the nearest)\b", named[0])
    ):
        named = None
    if named:
        return result("named_reference", named[0])
    thermal = re.search(r"\b(?:thermal|warmest|infrared|heat signature|heat radiation)\b", t)
    if thermal:
        return result("thermal_condition", thermal[0])
    # In English compounds the right-hand noun is normally the head. Some
    # complete object names contain lexicalised body or component words.
    main_noun = re.sub(
        r"\b(?:flower bed|dual head light|hand trolley|hand truck|antler velvet|bar stool)\b",
        "entity",
        head,
    )
    body = PART.search(main_noun)
    if body or re.search(
        r"\bperson's sneaker|\b(?:line|row) of text\b|^.*\bof the branches|^.*\brailing on the.*?fence|"
        r"^.*\bfixed rod|^.*\bfigure on the|^.*\bpainted (?:area|part|section)\b",
        t,
    ):
        return result("part_or_region", head)
    host = re.search(
        r"\b(?:carried by|worn by|weared by|attached to|held in|behind|on top of|"
        r"to the (?:left|right) of|on the (?:left|right) side of|at the (?:bottom|top)[ -](?:left|right) corner of|"
        r"sitting at the|sitting on the bench|walking behind|supporting the .*?sign|under the|on the snack cart)"
        r"\b[^,.;]*?\b(?:closest|nearest|furthest|farthest)\b",
        t,
    )
    if not host:
        host = re.search(
            r"\b(?:in front of|beside|next to)\s+(?:the|a|an)\s+"
            r"(?:(?!and\b|or\b)[\w'-]+\s+){1,5}?(?:closest|nearest|furthest|farthest)\b", t
        )
    if host:
        return result("host_condition", host[0])
    group = re.search(
        r"^row\b|^(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[2-9]|\d{2,})\b|^.*?\brow of (?:small |curb)|"
        r"\b(?:among|between|of) the (?:two|three|four) (?:\w+ ){0,5}(?:nearest|farthest|closest|furthest)\b|"
        r"\bbetween the nearest and furthest\b|\btree and leaves\b",
        t,
    )
    if group:
        return result("group_or_subset", group[0])
    image_order = re.search(r"\b(?:from (?:the )?(?:left|right|top|bottom)\b|(?:left to right|right to left|top to bottom|bottom to top))", t)
    if nums and image_order:
        return result("image_ordinal", image_order[0])
    if (direct_ordinal or sequence) and nums:
        n = direct_ordinal if direct_ordinal else nums[0]
        return result("camera_ordinal", (direct_ordinal or sequence)[0], ordinal_number(n.group(1)))
    axis = re.search(
        r"^\w*(?:leftmost|rightmost|uppermost|lowermost)\b|"
        r"\b(?:first|second|third|fourth|\d+(?:st|nd|rd|th))\b.{0,100}\b(?:from|on) the (?:left|right)\b",
        t,
    )
    if nums or axis:
        return result("image_ordinal", (axis or nums[0])[0])
    compound = re.search(
        r"\b(?:closest biggest|rustiest|thickest|most flowers|lowest bloom|larger .+?of the two|"
        r"near to far|rightmost support|furthest right|nearest and furthest|"
        r"closer to the camera than the (?!similar)\w+|under the tree shade that is closest|"
        r"closest foreground object held|(?:nearest|closest) (?:to the )?(?:left|right)\b)\b",
        t,
    )
    if compound:
        return result("compound_or_unclear", compound[0])
    if not compare or not direction:
        return result("scene_description", t)
    # Remove positional phrases that happen to use anatomical words.
    tail = prefixless[len(head) :]
    tail = re.sub(
        r"\b(?:farther|further|furthest|farthest) back\b|\b(?:in|on the) front of\b|"
        r"\b(?:front|back) (?:of the scene|of the frame|of the room|wall|bollards)\b",
        " ",
        tail,
    )
    tail = re.sub(
        r"\bhand (?:truck|trolley)\b|\b(?:person|man|woman|child|rider)'s "
        r"(?:right |left )?(?:hands?|feet|arms?|legs?)\b",
        " ",
        tail,
    )
    cue = BODY_CUE.search(tail)
    if cue:
        return result("whole_with_part_cue", cue[0], 1)
    relation = RELATION.search(t)
    if relation:
        return result("whole_with_relation", relation[0], 1)
    return result("whole_camera", compare[0], 1)
