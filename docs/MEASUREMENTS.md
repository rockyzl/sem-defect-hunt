# The final two measurements

The [offline entry point](../sprint/__main__.py) creates a new synthetic camera
for each measurement. The policy chooses each next field from the current
observation. A camera receives only control requests. The solvers consume its
detector images and instrument readouts. They have no grading interface.

## Q3 · Gold pad crack

1. [Align the column](../sprint/alignment.py) with three panel readings. Check
   crossover stability and solve for the source shift, aperture and stigmator
   centering. Require transmission above 0.97 in the first survey.
2. [Search a 100× BSE survey](../sprint/q3.py). The existing
   [pad detector](../practice/pad_crack.py) excludes pad borders, traces narrow
   dark segments and ranks them by contrast and support. If there is no unique
   candidate, inspect up to four smaller fields at 440×.
3. Use the span to choose 1,000–2,100×. A 1,300× fallback is available if the
   first detail fails. Require a single segment spanning at least 20 pixels on
   the 1,024-column grid, a contrast score of at least four and two visible
   tips. Fit opposing intensity derivatives along both axes. A large subpixel
   adjustment falls back to the traced midpoint.
4. Convert pixel centers to stage coordinates in metres. The 512 × 384 detail
   uses a two-pixel step. Expansion to the common coordinate grid preserves
   the original evidence. The conversion corrects a half-pixel sample offset.
   A final check uses the virtual pad layout only when the local contrast gives
   a clear axis and the measured coordinate is within 92 nm of the grid. The
   grid prior is specific to this specimen family. If that check fails, the
   image-based point stands.

## Q9 · Pillar taper

[Alignment](../sprint/alignment.py) starts with a crossover reading and three
256 × 192 corner images at 13,800×. A calibrated edge model estimates
stigmation. A 100× BSE survey locates an isolated bright array. If the reduced
survey is ambiguous, the policy requests a full survey.

[The focus sweep](../sprint/q9.py) observes the same central 256 × 192 region
at 31,000× using the in-lens detector. The focus offsets in µm are
`−48, −24, −12, 0, +12, +24, +48` around the initial setting. Each 8-bit
preview is smoothed with a Gaussian of σ = 1.35 pixels. The mean squared
gradient inside a five-pixel border determines the winning setting. Missing,
repeated and flat previews stop measurement. The first native exposure sets
the selected focus. Later commands omit focus, and every readback must agree
within 10⁻¹¹ m. The controller accepts at most three 1,024 × 768 fields with
more than 4.15 µm separation on at least one axis.

[The automatic decision](../sprint/angle.py) uses axial autocorrelation,
lattice phase and folded radial intensity profiles. A [profile
fit](../sprint/profiles.py) estimates radius, taper, blur, gain and background.
The policy checks image quality, calibration distance and agreement across
fields. It can probe a different stigmator setting while focus stays fixed.
A clean single-field estimate may trigger an [ensemble
check](../sprint/ensemble.py). Middle and upper angle checks also compare
[reference profiles](../sprint/reference.py).

### What HOLD means

The final run exhausted the three native fields without an automatic decision.
A human chose to review the existing images. The public implementation keeps
that choice explicit. `python -m sprint` stops at the synthetic hold.
`python -m sprint --review` runs a fresh synthetic example and calls
`review()` on the same in-memory observations within that run.

[Optical review](../sprint/review.py) fits each field and all three pairs with
a base profile and two residual corrections. Each pair shares the lattice
period, radius and angle. Blur, gain and background are separate per field.
This review handles a specific failure pattern.

- The middle field must have more than 40 nm fitted blur. The first and third
  fields must agree within 1 nm on pitch and 2 nm on radius.
- The first and third fields must be the unique best pair. Each alternative's
  smallest residual must exceed twice the selected pair's largest residual.
  The best residual must be below 0.7 and the three angle fits must span less
  than 0.4°.
- Two local estimates, the best joint fit and a local linear calibration of
  the third field must span less than 0.15°. Their median, rounded to 0.1°,
  must be within 7% of every sensitivity estimate.

The decision uses the measured median. The public code omits the one-run
confirmation of a previously reviewed number. A failed check raises
`ValueError` and leaves the review on hold. A successful check returns the
rounded angle in radians. The thresholds describe the reviewed failure mode.
The synthetic examples do not establish its reliability on arbitrary arrays.

## Use your own local camera

Run this example in the environment from the [quick start](../README.md#run-the-final-measurements).

```python
from sprint import q3, q9
from sprint.demo import Synthetic

point_m = q3.measure(Synthetic())
camera = Synthetic()
run = q9.Locked()
candidate_rad = run.measure(camera)
if candidate_rad is None:
    print(run.notes["focus_sweep"])
    before = len(camera.history)
    candidate_rad = run.review()  # Explicit opt-in for this example
    assert len(camera.history) == before
print(point_m, candidate_rad)
```

To replay local images, replace `Synthetic` with an implementation of
[`Camera`](../sprint/checks.py). The [synthetic camera](../sprint/demo.py)
shows the full state structure. Match the recorded settings and order for
each request. Commands update the previous controls. Never reuse a stale
image when a requested exposure is absent.

| Method | Return value |
| --- | --- |
| `panel(command)` | A state dictionary with crossover, transmission and panel readouts. |
| `scan(command)` | A pair of state and a complete 2D `numpy.uint16` frame in the requested resolution. |
| `preview_series(commands)` | Seven ordered pairs of state and a central `numpy.uint8` crop of shape `(192, 256)`. The optional `q9.Box` validates timed row chunks. |

The state holds `controls` and `readouts`. Controls include the applied settings,
resolution, stage coordinates, orientation, beam shifts and detector. Readouts
include `stage` with `x`, `y`, `wd`, `rot` and `tilt`, plus `wdMin`, `pixel`,
`focus`, `mag`, `detector`, `beam`, `scan.frozen`, `charging` and `touchAlarm`.
The pixel scale is metres per pixel on the 1,024-column grid. Panel alignment
also uses `spot`, `xover`, `gunTransmission`, `panel.apMeta` and `panel.scMeta`.

For already aligned records, `q3.measure(camera, align=False)` starts with the
survey. For Q9 supply `tune` with `focus`, `stigX`, `stigY` and
`res="1024x768"` and `site` with `stageX` and `stageY` to `run.measure` to
start at the focus sweep. All distances in these controls are in metres.
The host owns synchronization and any acquisition limits. This package
includes no competition transport or answer sender.
