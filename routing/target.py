"""Classify thermal/depth cues, target cardinality and requested parts."""
def choose_route(value):
    # Priority is based on the requested task, never on an ID or a saved box.
    if value['needs_ir'] and value['needs_depth']: return 'ir_depth'
    if value['needs_ir']: return 'ir'
    if value['needs_depth']: return 'depth'
    if value['target_count'] is not None: return 'counted_group'
    if value['anatomical_part_target']: return 'part_p2'
    return 'ordinary'

import re

RULE_VERSION = "query_target_attachment_required_aux_v2"

RULE_NOTES = (
    "English lexical rules, not an unrestricted language understanding model.",
    "Explicit final-target cardinalities only; reference counts never promote a group.",
    "Anatomy is a target-head decision; body features describing a whole animal do not count.",
    "Foreground, background, distant, image-edge directions and object-to-object proximity alone do not require Depth.",
    "Unfamiliar anatomy or ambiguous attachment may stay ordinary rather than be guessed.",
    "No question IDs, expected dataset size, image areas, predictions, or human answers are consulted.",
)

_COUNTS = dict(zip(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split(), range(2, 21)))

_CARD = r"(?:" + "|".join(_COUNTS) + r"|[2-9]|[1-9]\d+)"

_ORD = r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+(?:st|nd|rd|th))"

_EXTREME = r"(?:leftmost|rightmost|topmost|bottommost|uppermost|lowermost|frontmost|rearmost)"

_PREFIX = re.compile(
    r"^\s*(?:(?:please|kindly)\s+)?(?:find|locate|identify|mark|select|show|highlight|box|"
    r"point\s+out|draw\s+(?:a\s+)?(?:bounding\s+)?box\s+(?:around|for))\s+"
    r"(?:(?:me|us)\s+)?", re.I)

_DIRECTION_PREFIX = re.compile(
    r"^\s*(?:counting\s+)?(?:from\s+)?(?:left\s+to\s+right|right\s+to\s+left|"
    r"top\s+to\s+bottom|bottom\s+to\s+top)\s*[,;:]\s*", re.I)

_HEAD_END = re.compile(
    r"\b(?:with|without|whose|which|that|who|wearing|carrying|holding|featuring|"
    r"standing|sitting|lying|resting|located|positioned|mounted|attached|placed|"
    r"carried|held|worn|touched|blocked|hidden|occluded|covered|being|"
    r"lowering|stretching|lifting|looking|pushing|pulling|walking|running|"
    r"facing|pointing|bending|reaching|touching|gripping|grasping|pecking|sniffing|"
    r"is|are|has|have|having|showing|raising|displaying|reading|indicating|"
    r"on|in|under|above|below|beside|near|between|against|around|behind|before|"
    r"after|from|to|for|over|among|amongst|by|while)\b|[,;.!?]", re.I)

_OWNER_END = re.compile(
    r"\b(?:with|without|which|that|who|wearing|carrying|holding|featuring|near|"
    r"between|beside|behind|above|below|under|against|around|on|in|at|by|from|to)\b|[,;.!?]", re.I)

_PAIR_SINGLE = re.compile(
    r"\b(?:glasses|eyeglasses|spectacles|sunglasses|goggles|jeans|trousers|pants|"
    r"shorts|leggings|scissors|binoculars|pliers|tongs)\b", re.I)

_COUNT_ATTRIBUTE = re.compile(
    r"^(?:" + _CARD + r")[\-\u2010-\u2015]\S+|^(?:" + _CARD +
    r")\s+(?:wheeled|legged|armed|headed|winged|storey|story|storied|toned|pronged)\b", re.I)

_PARTS = re.compile(
    r"\b(?:heads?|beaks?|bills?|necks?|humps?|horns?|antlers?|hands?|feet|foot|"
    r"(?:fore|hind)?paws?|(?:fore|hind)?legs?|wings?|tails?|feathers?|plumage|fur|backs?|hooves|hoof|ears?|"
    r"eyes?|mouths?|noses?|muzzles?|snouts?|trunks?|tusks?|claws?|fingers?|"
    r"thumbs?|toes?|arms?|forearms?|elbows?|shoulders?|knees?|ankles?|wrists?|"
    r"chests?|bellies|belly|abdomens?|torsos?|bod(?:y|ies)|faces?|foreheads?|cheeks?|chins?|"
    r"lips?|tongues?|teeth|tooth|fins?|flippers?|flukes?|tentacles?|antennae|"
    r"antenna|manes?|waists?|hips?|breasts?|shells?|scales?|skin)\b", re.I)

_BIO = re.compile(
    r"\b(?:animals?|birds?|mammals?|reptiles?|fish|fishes|insects?|people|persons?|"
    r"humans?|men|man|women|woman|boys?|girls?|children|child|babies|baby|"
    r"pedestrians?|riders?|cyclists?|drivers?|workers?|players?|athletes?|"
    r"lad(?:y|ies)|gentlem(?:an|en)|pacers?|runners?|students?|tourists?|"
    r"dancers?|singers?|chefs?|cooks?|teachers?|doctors?|nurses?|artists?|painters?|"
    r"photographers?|hikers?|walkers?|visitors?|passengers?|officers?|guards?|clowns?|"
    r"dogs?|pupp(?:y|ies)|cats?|kittens?|camels?|crows?|ravens?|parrots?|macaws?|"
    r"deer|fawns?|reindeer|elk|moose|monkeys|monkey|lemurs?|apes?|gorillas?|chimpanzees?|"
    r"horses?|pon(?:y|ies)|zebras?|donke(?:y|ys)|mules?|giraffes?|elephants?|rhinos?|"
    r"okapis?|tapirs?|antelopes?|gazelles?|ibex(?:es)?|impalas?|oryx(?:es)?|"
    r"meerkats?|capybaras?|sloths?|armadillos?|porcupines?|hedgehogs?|"
    r"rhinoceroses|rhinoceros|hippos?|hippopotamuses|lions?|tigers?|leopards?|"
    r"cheetahs?|bears?|pandas?|wolves|wolf|foxes|fox|raccoons?|otters?|seals?|"
    r"walruses|walrus|rabbits?|hares?|squirrels?|mice|mouse|rats?|hamsters?|"
    r"cows?|cattle|oxen|ox|bulls?|yaks?|buffalo|bison|sheep|lambs?|goats?|pigs?|"
    r"boars?|alpacas?|llamas?|kangaroos?|koalas?|ostriches|ostrich|emus?|"
    r"flamingos?|swans?|ducks?|geese|goose|cranes?|herons?|egrets?|storks?|"
    r"pelicans?|pigeons?|doves?|sparrows?|eagles?|hawks?|owls?|penguins?|"
    r"chickens?|hens?|roosters?|turkeys|peacocks?|pheasants?|turtles?|"
    r"tortoises|tortoise|crocodiles?|alligators?|lizards?|snakes?|frogs?|"
    r"toads?|dolphins?|whales?|sharks?|octopuses|octopus|squids?|crabs?|"
    r"lobsters?|butterflies|butterfly|bees?|wasps?|beetles?|ants?|spiders?)\b", re.I)

_NONBIO = re.compile(
    r"\b(?:cars?|vehicles?|trucks?|buses?|trains?|aircraft|airplanes?|aeroplanes?|"
    r"planes?|helicopters?|boats?|ships?|bicycles?|bikes?|motorcycles?|engines?|"
    r"machines?|robots?|clocks?|watches|watch|nails?|screws?|bolts?|hammers?|"
    r"tables?|chairs?|stools?|beds?|sofas?|lamps?|streetlights?|lampposts?|"
    r"trees?|plants?|branches|branch|flowers?|leaves|leaf|signs?|buildings?|"
    r"walls?|doors?|windows?|roads?|paths?|rivers?|mountains?|poles?|posts?|"
    r"hills?|coins?|bottles?|cups?|cables?|keys?|keys?|dusters?|boards?|"
    r"pipes?|trumpets?|instruments?|cups?|cameras?|screens?|televisions?)\b", re.I)

_PART_ATTRIBUTE_SUFFIX = re.compile(
    r"^\s*(?:shaped|colored|coloured|patterned|printed|covered|like|design|pattern|"
    r"print|logo|symbol|label|sign|button|handle|support|rest|board|light|lamp|"
    r"camera|duster|chair|table|machine|device|remote|watch|clock|statue|sculpture|"
    r"mask|cart|trolley|truck|bag|band|bracelet|strap|shoe|sneaker|boot|sock|coat|jacket)\b", re.I)

_BIO_INTRINSIC = re.compile(
    r"^(?:beaks?|humps?|antlers?|(?:fore|hind)?paws?|hooves|hoof|plumage|fur|muzzles?|snouts?|"
    r"tusks?|claws?|fingers?|thumbs?|toes?|forearms?|elbows?|knees?|ankles?|"
    r"wrists?|bellies|belly|abdomens?|torsos?|foreheads?|cheeks?|chins?|lips?|"
    r"tongues?|teeth|tooth|flippers?|flukes?|tentacles?|manes?)$", re.I)

_BODY_REPRESENTATION = re.compile(r"\b(?:dolls?|puppets?|mannequins?|humanoid|human[ -]shaped|animal[ -]shaped)\b", re.I)

_REPRESENTED_PART = re.compile(r"^(?:heads?|faces?|eyes?|ears?|mouths?|noses?|hands?|arms?|legs?|feet|foot|tails?|wings?)$", re.I)

_ANATOMY_WRAPPER = re.compile(
    r"^(?:(?:visible|exposed|uncovered|upper|lower|left|right|top|bottom|front|rear)\s+)*"
    r"(?:part|portion|section|region|area|corner|tip|end)\s+of\s+(?:(?:the|a|an)\s+)?", re.I)

_THERMAL = re.compile(
    r"\b(?:infrared|infra[\- ]red|thermal|thermographic|thermography|temperature|"
    r"temperatures|heat|hottest|warmest|coldest|coolest|hotter|warmer|colder|cooler|"
    r"hot|warm|cold|cool)\b", re.I)

_IR_DEVICE = re.compile(
    r"^(?:infrared|infra[\- ]red|thermal)\s+(?:security\s+|surveillance\s+)?"
    r"(?:cameras?|sensors?|heaters?|lamps?|lights?|emitters?|remotes?|devices?|"
    r"insulation|clothing|underwear|blankets?)\b|^heat\s+(?:pumps?|exchangers?|sinks?|guns?)\b", re.I)

_TEMP_COLOUR_OR_IDIOM = re.compile(
    r"^(?:hot|warm|cold|cool)[\s-]+(?:(?:dark|light|pale|bright|deep)[\s-]+)?"
    r"(?:pink|red|orange|yellow|green|blue|purple|violet|grey|gray|white|black|"
    r"colou?red?|tone|toned|looking|look|style)\b|^hot[\s-]+(?:dogs?|air[\s-]+balloons?)\b|"
    r"^(?:hot|hottest)[\s-]+selling\b|^cold[\s-]+storage\b|^(?:warm[\s-]+up|cool[\s-]+down)\b", re.I)

_CAMERA_ANCHOR = r"(?:camera(?:\s+(?:lens|viewpoint))?|viewpoint|viewer|observer|photographer|lens)"

_DEPTH_EXPLICIT = re.compile(
    r"\b(?:depth\s+(?:image|map|channel|view|data|information|ordering|order|separation|measurement|values?)|(?:nearest|closest|farthest|furthest|"
    r"nearer|closer|farther|further)\s+(?:(?:away\s+)?(?:from|to)\s+)?(?:the\s+)?"
    r"(?:camera|viewer|observer|lens)|(?:near|far)\s+(?:from|to)\s+(?:the\s+)?"
    r"(?:camera|viewer|observer)|(?:camera|viewer|observer)[\u2019']s\s+(?:nearest|"
    r"closest|farthest|furthest)|frontmost|rearmost|(?:near\s*(?:-|to)\s*far|far\s*(?:-|to)\s*near))\b", re.I)

_RANK_DISTANCE = re.compile(r"\b(?:nearest|closest|farthest|furthest|nearer|closer|farther)\b", re.I)

_OTHER_ANCHOR = re.compile(r"^\s*(?:(?:away|distance)\s+)?(?:to|from)\s+(?!left\b|right\b|top\b|bottom\b)", re.I)

def _clean_start(query):
    text = query.strip()
    for _ in range(3):
        changed = _PREFIX.sub("", text, count=1)
        if changed == text:
            break
        text = changed.lstrip()
    text = _DIRECTION_PREFIX.sub("", text, count=1)
    # Articles are grammatical wrappers, not part of the target head.
    return re.sub(r"^(?:the|a|an)\s+", "", text, count=1, flags=re.I).strip()

def _head_phrase(text):
    # Distance adjectives can precede the noun. They are not clause endings:
    # splitting at an initial 'closest' used to expose the entire sentence,
    # including incidental hands/legs in later descriptions.
    return _HEAD_END.split(text, maxsplit=1)[0].strip(" \t\r\n:,-")

def _quantity(text):
    if _COUNT_ATTRIBUTE.match(text):
        return None, None, "cardinality_is_an_object_attribute"
    patterns = (
        ("cardinal_target", r"^(?:(?:leftmost|rightmost|upper|lower|front|rear|first|last)\s+)?(?P<count>" + _CARD + r")(?:\s+of\s+(?:the\s+)?)?\s+(?P<member>.+)$"),
        ("counted_collection", r"^(?:group|set|cluster|row|collection|flock|herd)\s+of\s+(?:the\s+)?(?P<count>" + _CARD + r")\s+(?P<member>.+)$"),
        ("both_target", r"^both(?:\s+of)?\s+(?:the\s+)?(?P<member>.+)$"),
        ("pair_target", r"^(?:(?:" + _ORD + r"|" + _EXTREME + r"|left|right|upper|lower)\s+)?(?:pair|couple)\s+of\s+(?P<member>.+)$"),
    )
    for reason, pattern in patterns:
        match = re.match(pattern, text, re.I)
        if not match:
            continue
        member = _head_phrase(match.group("member"))
        if reason == "pair_target" and _PAIR_SINGLE.search(member):
            return None, None, "pair_denotes_one_lexical_object"
        if _COUNT_ATTRIBUTE.match((match.groupdict().get("count") or "two") + " " + member):
            return None, None, "cardinality_is_an_object_attribute"
        token = match.groupdict().get("count")
        number = 2 if token is None else (_COUNTS[token.lower()] if token.lower() in _COUNTS else int(token))
        return number, text[:match.start("member")].strip(), reason
    if re.search(r"\b(?:" + _CARD + r"|both|pair|couple)\b", text, re.I):
        return None, None, "quantity_not_attached_to_final_target_head"
    return None, None, "no_explicit_final_target_count"

def _anatomy(text, head):
    # Examine only the requested head; a later 'with a long neck' is an attribute.
    # 'Part of a person's arm' is a smaller anatomical scope, not an object
    # owned by an arm. Remove only transparent region/part wrappers.
    anatomy_head = head
    for _ in range(2):
        changed = _ANATOMY_WRAPPER.sub("", anatomy_head, count=1)
        if changed == anatomy_head:
            break
        anatomy_head = changed
    part_matches = list(_PARTS.finditer(anatomy_head))
    if not part_matches:
        return False, None, "no_anatomical_word_in_requested_head"
    for match in part_matches:
        prefix, suffix = anatomy_head[:match.start()], anatomy_head[match.end():]
        if _PART_ATTRIBUTE_SUFFIX.match(suffix.lstrip("-\u2010\u2011\u2013\u2014 ")):
            continue
        # In compressed noun phrases, an accessory head can follow a body
        # modifier plus color/material adjectives: 'right hand wool glove'.
        # This differs from 'hand wearing a glove', whose head ends before
        # wearing, and from an anatomical 'hand of/on ...' owner relation.
        if re.match(r"^\s*(?!of\b|on\b|belonging\b)(?:[\w-]+\s+){0,6}"
                    r"(?:gloves?|mittens?|shoes?|sneakers?|boots?|socks?|masks?|"
                    r"bracelets?|wristbands?|scarves|scarfs?|hats?|helmets?)\b", suffix, re.I):
            continue
        # Action predicates can be novel. A subject followed by a separate
        # possessive pronoun + body part ('otter washes its paws') still asks
        # for the subject, unlike a noun possessive ('otter's paws'). This
        # attachment test avoids maintaining an endless action-verb list.
        pronoun = re.search(r"\b(?:its|his|her|their)\b", prefix, re.I)
        if pronoun and _BIO.search(prefix[:pronoun.start()]):
            continue
        # A noun before 'of' is the requested target; part words after 'of'
        # belong to the owner/reference and cannot redefine that target.
        scope_prefix = re.sub(r"^(?:both|" + _CARD + r")(?:\s+of\s+(?:the\s+)?)\s*", "", prefix, count=1, flags=re.I)
        scope_prefix = re.sub(r"^(?:pair|couple|group|set|cluster|row|collection|flock|herd)\s+of\s+(?:the\s+)?", "", scope_prefix, count=1, flags=re.I)
        if re.search(r"\bof\b", scope_prefix, re.I):
            continue
        # A body word preceding the actual animal noun is an attribute in
        # 'white fur rabbit', 'long neck bird', 'black tail cat'. A possessive
        # or an 'of' construction reverses that attachment: 'rabbit's fur'
        # and 'fur of a rabbit' really request the body part.
        if _BIO.search(suffix) and not re.match(r"^\s*(?:of|on|belonging\s+to)\b", suffix, re.I):
            continue
        # 'deer head' and 'deer's head' are anatomy. 'bird head statue' is an
        # object/statue of a head and intentionally stays ordinary when unclear.
        owner_region = _OWNER_END.split(anatomy_head, maxsplit=1)[0]
        # For head-on/on-the... constructions include a short direct owner NP.
        # An immediate owner relation is relevant; a later 'of' inside a
        # descriptive/reference clause is not the owner of the target part.
        rest_after_part = anatomy_head[match.end():]
        # Recover the immediate owner from the full text, not the truncated
        # head. E.g. 'ear of a sitting fox' ends at 'sitting' in head parsing,
        # but that adjective precedes the owner's noun instead of starting a
        # new relation clause.
        part_in_text = next((item for item in _PARTS.finditer(text)
                             if item.group(0).lower() == match.group(0).lower()), None)
        if part_in_text:
            rest_after_part = text[part_in_text.end():]
        owner_match = re.match(r"\s*(of|on|belonging\s+to)\s+(?:the\s+|a\s+|an\s+)?([^,;.!?]+)", rest_after_part, re.I)
        if owner_match:
            # Discard downstream camera, tree, table, etc. references after
            # the immediate owner, rather than leaking those nouns back in.
            raw_owner = re.sub(r"^(?:(?:sitting|standing|sleeping|lying|resting|running|walking|crouching|kneeling)\s+)+", "", owner_match.group(2), flags=re.I)
            direct_owner = _HEAD_END.split(raw_owner, maxsplit=1)[0]
            owner_region = prefix + " " + direct_owner
        bio = bool(_BIO.search(owner_region))
        nonbio = bool(_NONBIO.search(owner_region))
        # A compound non-biological owner before the part ('tree trunk',
        # 'clock hand') cannot be rescued by an animal reference later on.
        if _NONBIO.search(prefix) and not _BIO.search(prefix):
            continue
        if re.search(r"\b(?:tree|palm|wood|wooden|plant)\s+(?:trunk|bark|branch|branches)\b", anatomy_head, re.I):
            continue
        # A biological owner takes precedence over incidental adjectives only
        # when the non-biological noun is after a relational clause, not here.
        if nonbio and not bio:
            return False, None, "body_word_has_nonbiological_owner_or_head"
        if bio:
            return True, match.group(0), "explicit_part_with_biological_owner"
        if _BODY_REPRESENTATION.search(owner_region) and _REPRESENTED_PART.fullmatch(match.group(0)):
            return True, match.group(0), "explicit_body_part_of_figure"
        if owner_match and owner_match.group(1).lower() != "on":
            return False, None, "explicit_owner_has_no_biological_evidence"
        # A hand performing a biological grasp is explicit even if 'person'
        # is absent. Do not generalize bare hand/arm/head to clock machinery.
        if re.fullmatch(r"hands?", match.group(0), re.I) and re.search(
                r"\b(?:holding|grasping|gripping|carrying|touching|reaching)\b", rest_after_part, re.I):
            return True, match.group(0), "requested_hand_with_biological_action"
        if re.fullmatch(r"(?:hands?|feet|foot)", match.group(0), re.I) and (
                re.search(r"\b(?:bare|unshod|naked|exposed|uncovered)\b", prefix, re.I)
                or re.match(r"^\s*(?:my|your|his|her|their|our)\s+", prefix, re.I)
                or _THERMAL.search(text)):
            return True, match.group(0), "requested_limb_with_explicit_body_context"
        # Certain body nouns are unambiguously biological without an owner.
        # Ambiguous bare head/hand/arm/trunk/wing remain ordinary.
        if _BIO_INTRINSIC.fullmatch(match.group(0)) and not nonbio:
            return True, match.group(0), "intrinsically_anatomical_target_head"
    return False, None, "anatomy_attachment_or_sense_is_not_explicit"

def _ir(query):
    matches = list(_THERMAL.finditer(query))
    for match in matches:
        rest = query[match.start():]
        if _IR_DEVICE.match(rest):
            # Device names alone are not thermal evidence. A later explicit
            # thermal/temperature word is considered on its own loop pass;
            # generic 'in the image/view' must not activate this branch.
            continue
        if _TEMP_COLOUR_OR_IDIOM.match(rest):
            continue
        return True, match.group(0), "thermal_or_temperature_evidence"
    return False, None, "no_required_thermal_or_temperature_cue"

def _depth(query, text, head):
    explicit = _DEPTH_EXPLICIT.search(query)
    if not explicit:
        explicit = re.search(
            r"\b(?:minimum|maximum|shortest|longest|smallest|greatest|least) distance "
            r"(?:to|from) (?:(?:the|our) )?" + _CAMERA_ANCHOR + r"\b", query, re.I
        )
    if explicit:
        return True, explicit.group(0), "explicit_camera_depth_or_depth_modality"
    # 'Closest car to the camera' allows the ranked noun phrase between the
    # comparison and its camera anchor. Stop at a different explicit anchor:
    # 'closest car to the gate beside a camera' is NOT camera-depth ranking.
    for match in _RANK_DISTANCE.finditer(query):
        after = query[match.end():]
        short = re.split(r"[,;.!?]|\b(?:with|whose|which|that|who|wearing|carrying|holding|being)\b", after, maxsplit=1, flags=re.I)[0]
        anchor = re.search(r"\b(?:to|from|than)\s+(?:the\s+)?([^,;.!?]+)", short, re.I)
        if anchor and re.match(_CAMERA_ANCHOR + r"\b", anchor.group(1), re.I):
            return True, query[match.start():match.end() + anchor.end()], "ranked_target_with_camera_anchor"
    qualitative = re.search(
        r"\b(?:close|near|far|nearby|faraway|(?:a\s+)?(?:relatively\s+)?long\s+(?:distance|way))\s+"
        r"(?:away\s+)?(?:to|from)\s+(?:the\s+)?" + _CAMERA_ANCHOR + r"\b", query, re.I)
    if qualitative:
        return True, qualitative.group(0), "explicit_qualitative_camera_distance"
    # 'Closest to the gate' measures object-to-object distance, not depth.
    # Bare closest/farthest requires view-distance ranking by ordinary English
    # convention; left/right direction phrases do not change that to cardinality.
    for match in _RANK_DISTANCE.finditer(query):
        after = query[match.end():]
        before = query[:match.start()]
        # 'screen-top-nearest', 'lower-right-nearest', 'gate-nearest' name an
        # image direction or landmark, not viewer distance. Ordinal hyphens
        # such as 'second-closest person' still have their distance meaning.
        hyphen_prefix = re.search(r"([\w-]+)-$", before)
        if hyphen_prefix and not re.fullmatch(_ORD + r"|camera|viewer|lens", hyphen_prefix.group(1), re.I):
            continue
        if _OTHER_ANCHOR.match(after):
            continue
        # Postpositive 'the tree nearest the wall/image edge' has an
        # implicit 'to' before its landmark. That is not a bare depth rank.
        if re.match(r"\s+(?:the|a|an)\s+", after, re.I):
            continue
        if re.match(r"\s+(?:(?:to|towards?)\s+(?:the\s+)?)?(?:left|right|top|bottom|up|down|above|below)\b", after, re.I):
            continue
        # Preposed rank: 'farthest tree from the gate'. Examine the short
        # ranked noun phrase, stopping before a separate relative clause.
        short = re.split(r"\b(?:with|whose|which|that|who|wearing|carrying)\b|[,;.!?]", after, maxsplit=1, flags=re.I)[0]
        if re.search(r"\b(?:to|from)\s+", short, re.I):
            continue
        # A named landmark may intervene in 'animal closest to the trough'.
        # Direct from/to is handled above; adjectives after a ranked noun
        # remain accepted only when no unbound landmark phrase follows.
        return True, match.group(0), "unanchored_camera_distance_rank"
    return False, None, "no_required_camera_depth_cue"

def rule_explain(query):
    """Return the six-field classification plus inspectable rule diagnostics."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    text = _clean_start(query)
    head = _head_phrase(text)
    count, count_span, count_reason = _quantity(text)
    part, part_span, part_reason = _anatomy(text, head)
    infrared, ir_span, ir_reason = _ir(query)
    depth, depth_span, depth_reason = _depth(query, text, head)
    spans = []
    for span in (ir_span, depth_span, count_span, part_span):
        if span and span in query and span not in spans:
            spans.append(span)
    # Requested head is copied when possible, otherwise preserve full original
    # meaning. Classification never changes the query sent to the predictor.
    requested = head if head and head in query else query.strip()
    value = {"requested_target": requested, "needs_ir": bool(infrared),
             "needs_depth": bool(depth), "target_count": count,
             "anatomical_part_target": bool(part), "evidence_spans": spans}
    return {"classification": value, "rule_version": RULE_VERSION,
            "requested_head": head, "count_rule": count_reason,
            "part_rule": part_reason, "ir_rule": ir_reason,
            "depth_rule": depth_reason,
            "limitations": list(RULE_NOTES)}

def rule_classify(query):
    """Compatible with validate_route: exactly six JSON-serializable fields."""
    return rule_explain(query)["classification"]
