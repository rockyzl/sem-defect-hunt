"""Re-run Q9 image diagnostics before consulting archived verdicts.

From sem-defect-hunt, python -B practice/validation/stability9.py ..
The three ZIPs are personal evidence and stay outside the repository.
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from . import angle_guard, read9
else:
    import angle_guard, read9

GROUPS = (('Paired', 8), ('Validation', 11), ('Followup', 14))
VARIANTS = ('original', 'noise_1pct', 'blur_1px')


def interval(value):
    """Values of the unknown positive truth consistent with a passing answer."""
    x = Fraction(str(value))
    if x <= 0:
        raise ValueError('Expected a positive angle')
    return 10*x/11, 10*x/9


def certificate(candidate, observed):
    """Exact implication test, including exclusions from unsuccessful submissions.

    A pass gives a closed interval. A miss excludes a closed interval. All
    predicates are constant between successive endpoints. With a known pass,
    neither exterior region is feasible. All arithmetic uses decimal rationals.
    """
    constraints = []
    for value, accepted in observed:
        if type(accepted) is not bool:
            raise ValueError('Expected binary verdict')
        constraints.append((*interval(value), accepted))
    if not any(ok for _, _, ok in constraints):
        raise ValueError('Need an accepted anchor')
    ca, cb = interval(candidate)
    points = sorted({ca, cb} | {x for a,b,_ in constraints for x in (a,b)})
    probes = points + [(a+b)/2 for a,b in zip(points, points[1:])]
    choices = {ca <= x <= cb for x in probes
               if all((a <= x <= b) == ok for a,b,ok in constraints)}
    if not choices:
        raise ValueError('Contradictory feedback')
    return 'ambiguous' if len(choices) == 2 else ('must_pass' if True in choices else 'must_fail')


def prepare(archive, root, run, rows):
    folder = root / f'q9r{run}'
    folder.mkdir()
    events = []
    seen = set()
    for f in sorted(rows, key=lambda r:r['frame']):
        c = f['controls']
        if c['mag'] < 100000:
            continue
        i = f['frame']
        content = archive.read(f['file'])
        if sha256(content).hexdigest() != f['sha256'] or i in seen:
            raise ValueError('Corrupt or duplicate frame')
        seen.add(i)
        name = folder / f'f{i}.png'
        name.write_bytes(content)
        # The oldest export lacked a scan counter. Its sequence index is a
        # surrogate, so that export cannot independently prove scan freshness.
        rr = dict(beam=True, touchAlarm=False, pixel=f['pitch_m'], charging=f['charging'],
                  scan=dict(frame=f.get('scan_frame', i)))
        name.with_suffix('.json').write_text(json.dumps(dict(readouts=rr, controls=c)))
        events.append(dict(frame=i, mag=c['mag'], det=c['detector'], image=name.name))
    if len(events) < 4:
        raise ValueError('Missing paired images')
    (folder/'trace.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    return max(seen)


def diagnostics(root, run, variant):
    original = read9.measure
    rng = np.random.default_rng(24017 + run)

    def measure(image, pitch):
        a = np.asarray(image)
        if a.shape != (768,1024) or a.dtype != np.uint16:
            raise ValueError('Expected native 16-bit scan')
        if variant == 'noise_1pct':
            a = np.clip(np.rint(a + rng.normal(0, 655.35, a.shape)), 0, 65535).astype('uint16')
        elif variant == 'blur_1px':
            a = np.rint(gaussian_filter(a.astype(float),1.)).astype('uint16')
        elif variant != 'original':
            raise ValueError('Unexpected variant')
        return original(a, pitch)

    with patch.object(read9, 'ROOT', root), patch.object(read9, 'measure', measure):
        report = read9.inspect(run)
    flags = angle_guard.advise(report)
    status = ('hold' if flags['read9_hold'] else
              'shared_bias' if flags['shared_bias_risk'] else
              'uncorroborated' if not flags['comparison_available'] else 'no_alert')
    return dict(status=status, compared_sites=flags['compared_sites'],
                advisory=flags['advisory'], estimate=report['review_rad'])


def evaluate(run, reports, observations):
    baseline = reports['original']
    out = {}
    for key,row in reports.items():
        guess = row['estimate']
        ref = baseline['estimate']
        result = 'withheld' if guess is None else certificate(guess, observations)
        drift = None if ref is None or guess is None else round(100*abs(guess/ref-1), 4)
        out[key] = dict(status=row['status'], compared_sites=row['compared_sites'],
                        implication=result, delta_from_original_pct=drift,
                        advisory_changed=row['advisory']!=baseline['advisory'])
    return dict(run=run, actual_first_accepted=observations[0][1], tests=out)


def audit(directory):
    evidence = {}
    # No answers, scores or outcome metadata enter the image reader.
    for group, start in GROUPS:
        with ZipFile(directory/f'SEM_{group}_Evidence.zip') as z, TemporaryDirectory() as tmp:
            frames = json.loads(z.read('frames.json'))
            for run in range(start,start+3):
                rows = [r for r in frames if r['q']==9 and r['practice_run']==run]
                stop = prepare(z, Path(tmp), run, rows)
                evidence[run] = (stop, {k:diagnostics(Path(tmp),run,k) for k in VARIANTS})

    runs = []
    for group,start in GROUPS:
        with ZipFile(directory/f'SEM_{group}_Evidence.zip') as z:
            submissions = json.loads(z.read('submissions.json'), parse_float=str)
            for run in range(start,start+3):
                trials = sorted((s for s in submissions if s['q']==9 and s['practice_run']==run),
                                key=lambda s:s['attempt'])
                stop, reports = evidence[run]
                if not trials or trials[0]['attempt']!=1 or trials[0]['frame']!=stop:
                    raise ValueError('Invalid first-answer prefix')
                if any(s['feedback']!=('correct' if s['accepted'] else 'value out of tolerance')
                       for s in trials):
                    raise ValueError('Non-numeric reason')
                observed = [(s['answer_SI']['value'], s['accepted']) for s in trials]
                runs.append(evaluate(run, reports, observed))
    summary = {}
    for variant in VARIANTS:
        tests = [r['tests'][variant] for r in runs]
        summary[variant]=dict(status=dict(Counter(t['status'] for t in tests)),
                              implication=dict(Counter(t['implication'] for t in tests)),
                              advisory_changes=sum(t['advisory_changed'] for t in tests))
    return dict(scope='Nine previously observed Q9 specimens. Frozen read9 and angle_guard. No new scores.',
                assumptions=[
                    'Fixed positive true angle per run. A numeric answer passes iff relative error <= 10%.',
                    'An implication concerns the diagnostic angle, not the interactive submission. Ambiguous means both passing and failing truths are compatible with all observed verdicts.',
                    'Only images through the first submission were used. All numeric feedback is used after inference. Oldest three scans use archive frame indexes in lieu of scan counters.',
                    'Stress variants add Gaussian noise (SD 1% of 16-bit full scale, seed 24017 + run) or Gaussian blur (SD 1 pixel) to native frames. These are paired perturbations, not additional specimens.',
                    'Status hold is the original diagnostic withholding a value. Shared bias is an extra advisory and uncorroborated indicates too few comparable sites. No status authorizes submission.',
                    'The advisory was developed using these cases. It is not an out-of-sample estimate of accuracy.'],
                summary=summary, runs=runs)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(json.dumps(audit(parser.parse_args().directory),indent=2,allow_nan=False))
