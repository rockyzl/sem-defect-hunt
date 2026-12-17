"""Offline, conservative identification of one SEM task from plain text.

Only fixed patterns run. The result contains identifiers and reason codes,
never user text, expressions, commands or dynamically chosen functions.
"""
import re
import unicodedata


SLUGS = ('particle-find', 'particle-size', 'pad-crack', 'track-crack',
         'track-short', 'patch-etched', 'patch-unetched', 'gap-particle', 'cone-angle')
TITLES = ('loose particle', 'particle diameter', 'cracked pad', 'open track',
          'short circuit', 'missing pillars', 'unetched film', 'electrode gap',
          'pillar taper')
ID = re.compile(r'(?<![a-z0-9_-])(?:(?:try-)?hunt-)?(' + '|'.join(SLUGS)
                + r')(?![a-z0-9_-])')
NUMBER = re.compile(r'(?<![a-z0-9])(?:q(?:uestion)?\s*#?|#)\s*([0-9]+)(?![a-z0-9])')


def _description(text):
    def has(pattern):
        return re.search(pattern, text) is not None

    found = set()
    title = re.sub(r'^(?:sem defect hunt|practice \(0 points\))\s*[·:-]\s*', '', text).strip(' .?!')
    if title in TITLES:
        found.add(TITLES.index(title) + 1)

    particle = has(r'\bparticles?\b|\bspeck\b')
    pad = has(r'\bpads?\b|gold (?:contact|electrode)')
    if pad and has(r'crack|fissure|fractur|split'):
        found.add(3)

    m4 = has(r'(?<![a-z0-9])m\s*4(?![0-9])|fourth metal|metal[- ]?4')
    m3 = has(r'(?<![a-z0-9])m\s*3(?![0-9])|third metal|metal[- ]?3')
    wire = has(r'wire|track|trace|interconnect')
    broken = has(r'\bopen\b|break|broken|sever|discontinu|interrupt|crack')
    bridge = has(r'short(?:ed|ing)?\b|bridg|\bconnect(?:s|ing)?\b|joining')
    if broken and (wire or m4) and not (m3 and not m4):
        found.add(4)
    if (bridge or (m3 and particle)) and (wire or m3) and not (m4 and not m3):
        found.add(5)
    if particle and has(r'comb|finger|electrode.{0,16}gap|gap.{0,24}electrode'):
        found.add(8)

    # A centre/diameter request about the large loose particle is distinct
    # from the location of a particle bridging wires or sitting between fingers.
    large = has(r'large|biggest|\bbig\b|loose')
    locate = has(r'locat|where|position|coordinates?|cent(?:er|re)|\bfind\b')
    diameter = has(r'diameter|how (?:big|wide)|particle size')
    if particle and (large or not found.intersection({5, 8})):
        if diameter or (large and has(r'\bsize\b')):
            found.add(2)
        if large and locate and (2 not in found or has(r'coordinates?|position|cent(?:er|re) of|cent(?:er|re) and')):
            found.add(1)

    pillars = has(r'pillars?|nano[- ]?posts?')
    film = has(r'film|coating')
    square = has(r'square|patch')
    lens = has(r'meta[- ]?lens')
    side = has(r'side length|edge length|length of (?:a |the )?side|how (?:long|wide)')
    retained = has(r'un[- ]?etched|flat film|intact film|film (?:remains|intact)')
    bare = has(r'bare substrate|exposed substrate|etched away')
    missing = has(r'missing|removed|absent|without|no pillars|neither')
    # A question about whether film remains gives no basis for choosing Q6 or Q7.
    uncertain_film = film and has(r'\b(?:unsure|uncertain|not sure|do not know|whether)\b')
    if (retained and (square or film or lens)) or (side and (lens or film or (square and pillars))):
        found.add(7)
    if ((bare or (missing and film and pillars and not retained and not side))
            and (square or pillars or lens)) or (missing and pillars and locate and not retained):
        found.add(6)
    if uncertain_film and found.intersection({6, 7}):
        found.update((6, 7))
    if (pillars or lens or has(r'side[- ]?wall')) and has(r'angle|taper|slope|inclination'):
        found.add(9)
    return found


def resolve(question):
    """Return q, reason and candidate numbers. A null q requires clarification."""
    def result(reason, candidates=()):
        ids = sorted(candidates)
        return dict(q=ids[0] if reason in ('description', 'explicit') else None,
                    reason=reason, candidates=ids)

    if type(question) is int:
        question = str(question)
    if type(question) is not str or not question.strip() or len(question) > 8192:
        return result('invalid')
    text = ' '.join(unicodedata.normalize('NFKC', question).casefold().split())
    if text.isdecimal():
        text = 'q' + text
    explicit = {SLUGS.index(m[1]) + 1 for m in ID.finditer(text)}
    body = ID.sub(' ', text)
    if re.search(r'(?:try-)?hunt-|(?:q(?:uestion)?|#)\s*[0-9]+\s*(?:[/,&-]|and|or)\s*[0-9]', body):
        return result('invalid')
    for match in NUMBER.finditer(body):
        token = match[1]
        if re.fullmatch(r'0?[1-9]', token):
            value = int(token)
        else:
            return result('invalid')
        if not 1 <= value <= 9:
            return result('invalid')
        explicit.add(value)
    clues = _description(NUMBER.sub(' ', body).strip())
    candidates = explicit | clues
    if len(candidates) > 1:
        return result('conflict' if explicit else 'ambiguous', candidates)
    if not candidates:
        return result('unknown')
    return result('explicit' if explicit else 'description', candidates)
