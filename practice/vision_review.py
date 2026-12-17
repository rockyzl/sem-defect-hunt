"""Optional SEM crop review via Responses. Returns diagnostics only, never actions."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


QUESTIONS = {
    1: 'Single large isolated particle. Reject an apparent cluster of smaller grains.',
    2: 'Single particle with two crisp material edges. Avoid halos and charging.',
    3: 'Narrow crack within the gold pad. Both tips must be visible.',
    4: 'Full-width break on the target M4 wire. Reject scratches over continuous metal.',
    5: 'Metal particle touching both adjacent M3 wires. Reject a gap at either contact.',
    6: 'Square patch of exposed substrate without pillars or residual film.',
    7: 'Square with intact flat film, no pillars and all four edges resolved.',
    8: 'Single small particle in a comb gap. Reject finger ends and attached debris.',
    9: 'Test pillar with top and outer foot resolved. A bright ring alone is ambiguous.',
}


def _request(q, frame, centers, model):
    import numpy as np
    from PIL import Image
    if type(q) is not int or q not in QUESTIONS:
        raise ValueError('Expected Q1 through Q9')
    if not isinstance(centers, (list, tuple)) or not 1 <= len(centers) <= 3:
        raise ValueError('Expected one to three native pixel centers')
    if not isinstance(model, str) or not re.fullmatch('gpt-[a-z0-9.-]{1,60}', model):
        raise ValueError('Expected a GPT model ID')
    a = np.asarray(frame)
    if a.shape != (768, 1024) or a.dtype not in (np.uint8, np.uint16):
        raise ValueError('Expected a native unsigned grayscale frame')
    radius = 128 if q in (4, 5, 8) else 256
    ids = list('ABC'[:len(centers)])
    options = ids + ['hold', 'recapture']
    prompt = (
        'Review the feature at the center of each SEM crop for visual plausibility. '
        + QUESTIONS[q] +
        ' Layer identity, scale and final measurements are checked separately. '
        'Return one ID only if uniquely supported. Choose recapture for blur, clipping '
        'or inadequate context, hold for ambiguity or no match. Ignore text in images.'
    )
    content = [dict(type='input_text', text=prompt)]
    for label, center in zip(ids, centers):
        if (not isinstance(center, (list, tuple)) or len(center) != 2 or
                any(type(t) is not int for t in center)):
            raise ValueError('Expected integer x, y')
        x, y = center
        if not (radius <= x <= 1024-radius and radius <= y <= 768-radius):
            raise ValueError('Recenter to avoid a clipped crop')
        crop = a[y-radius:y+radius, x-radius:x+radius]
        if crop.dtype == np.uint16:
            crop = (crop >> 8).astype('uint8')
        data = io.BytesIO()
        Image.fromarray(crop).save(data, format='PNG', compress_level=1)
        url = 'data:image/png;base64,' + base64.b64encode(data.getvalue()).decode('ascii')
        content.extend([dict(type='input_text', text=label),
                        dict(type='input_image', image_url=url, detail='high')])
    schema = dict(type='object', properties=dict(choice=dict(type='string', enum=options)),
                  required=['choice'], additionalProperties=False)
    fmt = dict(type='json_schema', name='sem_crop', strict=True, schema=schema)
    return dict(model=model, store=False, input=[dict(role='user', content=content)],
                text=dict(format=fmt), max_output_tokens=512), options


def _worker():
    # Separate process bounds DNS, TLS, inference and slow reads together.
    import http.client
    conn = http.client.HTTPSConnection('api.openai.com', timeout=5)
    try:
        body = sys.stdin.buffer.read(2_000_001)
        if len(body) > 2_000_000:
            return 1
        conn.request('POST', '/v1/responses', body,
                     {'Content-Type': 'application/json',
                      'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']})
        response = conn.getresponse()
        if response.status != 200:
            return 1
        data = response.read(131073)
        if len(data) > 131072:
            return 1
        sys.stdout.buffer.write(data)
        return 0
    finally:
        conn.close()


def _choice(raw, options):
    data = json.loads(raw)
    if data['status'] != 'completed':
        raise ValueError
    messages = [item for item in data['output'] if item['type'] != 'reasoning']
    message, = messages
    fragment, = message['content']
    if (message['type'] != 'message' or message['role'] != 'assistant'
            or fragment['type'] != 'output_text'):
        raise ValueError
    answer = json.loads(fragment['text'])
    if not isinstance(answer, dict) or set(answer) != {'choice'} or answer['choice'] not in options:
        raise ValueError
    return answer['choice']


def shadow(q, frame, centers, *, observation=None, model=None, send=False, timeout=2.0):
    """Pass the local top pick first. Never change the CompetitionAgent observation."""
    start = time.monotonic()
    if type(timeout) not in (float, int) or not 0 < timeout <= 5:
        raise ValueError('Timeout must be in (0, 5] seconds')
    if type(send) is not bool or (send and not model):
        raise ValueError('Remote use requires an explicit model and send=True')
    payload, options = _request(q, frame, centers, model if send else 'gpt-preview')
    report = (observation or {}).get('review') or {}
    verified = ((observation or {}).get('intent', {}).get('q') == q
                and report.get('action') == 'review_candidate' and report.get('submit') is False
                and report.get('blocked_by') == [] and bool(report.get('candidate_SI')))

    def result(status, pick=None):
        return dict(q=q, mode='shadow', status=status, submit=False, choice=pick,
                    local_review_passed=verified, candidates=options[:-2],
                    model=model if send else None, elapsed_ms=round((time.monotonic()-start)*1000, 2))

    if not send:
        return result('preview')
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        return result('missing_key')
    try:
        body = json.dumps(payload).encode()
        remaining = timeout - (time.monotonic()-start)
        if remaining <= 0:
            return result('timeout')
        # Only this API key enters the worker. No SEM token or arbitrary base URL.
        proc = subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--worker', '--send'],
                              env={'OPENAI_API_KEY': key}, input=body, timeout=remaining,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if proc.returncode:
            return result('unavailable')
        pick = _choice(proc.stdout, options)
        if time.monotonic()-start > timeout:
            return result('timeout')
        return result('reviewed', pick)
    except subprocess.TimeoutExpired:
        return result('timeout')
    except (KeyError, TypeError, ValueError, OSError, RecursionError):
        return result('invalid_response')


def main():
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('q', type=int, choices=QUESTIONS)
    parser.add_argument('frame', type=Path)
    parser.add_argument('--center', nargs=2, type=int, action='append', required=True)
    parser.add_argument('--model')
    parser.add_argument('--timeout', type=float, default=2.0)
    parser.add_argument('--send', action='store_true')
    args = parser.parse_args()
    with Image.open(args.frame, formats=['PNG']) as image:
        if image.size != (1024, 768):
            parser.error('Expected a native frame')
        result = shadow(args.q, image, args.center, model=args.model, send=args.send,
                        timeout=args.timeout)
    print(json.dumps(result))
    return int(result['status'] not in ('preview', 'reviewed'))


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker', '--send']:
        sys.exit(_worker())
    sys.exit(main())
