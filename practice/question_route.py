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
CN = '零一二三四五六七八九'
ID = re.compile(r'(?<![a-z0-9_-])(?:(?:try-)?hunt-)?(' + '|'.join(SLUGS)
                + r')(?![a-z0-9_-])')
NUMBER = re.compile(r'(?<![a-z0-9])(?:q(?:uestion)?\s*#?|#)\s*([0-9]+)(?![a-z0-9])'
                    r'|第\s*([0-9]+|[零一二三四五六七八九十]+)\s*题')


def _description(text):
    def has(pattern):
        return re.search(pattern, text) is not None

    found = set()
    title = re.sub(r'^(?:sem defect hunt|practice \(0 points\))\s*[·:-]\s*', '', text).strip(' .?!')
    if title in TITLES:
        found.add(TITLES.index(title) + 1)

    particle = has(r'颗粒|粒子|微粒|粉尘|一粒.{0,10}灰|\bparticles?\b|\bspeck\b')
    pad = has(r'焊盘|金电极|金触点|接触垫|\bpads?\b|gold (?:contact|electrode)')
    if pad and has(r'裂|细缝|crack|fissure|fractur|split'):
        found.add(3)

    m4 = has(r'(?<![a-z0-9])m\s*4(?![0-9])|第四金属层|第4金属层|fourth metal|metal[- ]?4')
    m3 = has(r'(?<![a-z0-9])m\s*3(?![0-9])|第三金属层|第3金属层|third metal|metal[- ]?3')
    wire = has(r'导线|走线|金属线|互连线|wire|track|trace|interconnect')
    broken = has(r'断|开路|缺口|裂缝|\bopen\b|break|broken|sever|discontinu|interrupt|crack')
    bridge = has(r'短路|跨接|桥接|搭接|连接两|连通|short(?:ed|ing)?\b|bridg|\bconnect(?:s|ing)?\b|joining')
    if broken and (wire or m4) and not (m3 and not m4):
        found.add(4)
    if (bridge or (m3 and particle)) and (wire or m3) and not (m4 and not m3):
        found.add(5)
    if particle and has(r'梳齿|梳状|电极间|电极缝|指间|comb|finger|electrode.{0,16}gap|gap.{0,24}electrode'):
        found.add(8)

    # A centre/diameter request about the large loose particle is distinct
    # from the location of a particle bridging wires or sitting between fingers.
    large = has(r'大颗粒|大粒子|大微粒|较大|最大|松散|松动|large|biggest|\bbig\b|loose')
    locate = has(r'定位|位置|正中|在哪|哪里|坐标|中心|居中|寻找|找到|找出|locat|where|position|coordinates?|cent(?:er|re)|\bfind\b')
    diameter = has(r'直径|粒径|穿过圆心.{0,25}距离|有多大|多大|diameter|how (?:big|wide)|particle size')
    if particle and (large or not found.intersection({5, 8})):
        if diameter or (large and has(r'尺寸|大小|\bsize\b')):
            found.add(2)
        if large and locate and (2 not in found or has(r'坐标|位置|中心|定位|coordinates?|position|cent(?:er|re) of|cent(?:er|re) and')):
            found.add(1)

    pillars = has(r'纳米柱|柱阵列|柱子|测试柱|柱体|pillars?|nano[- ]?posts?')
    film = has(r'膜|film|coating')
    square = has(r'方块|方形|方斑|正方|square|patch')
    lens = has(r'超透镜|超构透镜|meta[- ]?lens')
    side = has(r'边长|对边间距|对边.{0,6}距离|边有多长|side length|edge length|length of (?:a |the )?side|how (?:long|wide)')
    retained = has(r'未刻蚀|没刻蚀|未蚀刻|平整.{0,5}膜面|没有刻蚀|保留.{0,8}膜|平坦.{0,5}膜|un[- ]?etched|flat film|intact film|film (?:remains|intact)')
    bare = has(r'裸露|基底.{0,3}露出|露出基底|裸基底|bare substrate|exposed substrate|etched away')
    missing = has(r'缺失|没了|不见了|消失|缺少|无柱|没有|去除|蚀掉|missing|removed|absent|without|no pillars|neither')
    if (retained and (square or film or lens)) or (side and (lens or film or (square and pillars))):
        found.add(7)
    if ((bare or (missing and film and pillars and not retained and not side))
            and (square or pillars or lens)) or (missing and pillars and locate and not retained):
        found.add(6)
    if text == '缺失纳米柱':
        found.add(6)
    if (pillars or lens or has(r'侧壁|side[- ]?wall')) and has(r'倾角|偏离竖直|夹角|锥度|倾斜角|角度|angle|taper|slope|inclination'):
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
    if re.search(r'(?:try-)?hunt-|(?:q|#|第)\s*[0-9一二三四五六七八九]+\s*(?:[/、,&和或-]|and|or)\s*[0-9一二三四五六七八九]', body):
        return result('invalid')
    for match in NUMBER.finditer(body):
        token = match[1] or match[2]
        if token in CN and len(token) == 1:
            value = CN.index(token)
        elif re.fullmatch(r'0?[1-9]', token):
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
