# SciencesLoop | SEM Defect Hunt

**Hackathon problem 3.2 · Final measurements and offline evaluation · December 17, 2026**

The final two measurements are in [sprint/](sprint/). **Q3** finds the midpoint
of a crack on a gold pad. **Q9** estimates pillar taper from vertical. It chooses
one focus from seven previews and holds it fixed for up to three full fields.
The final Q9 run paused for an explicit optical review of the three existing
fields. The review needed no additional images.

## Run the final measurements

Use Python 3.12 from the repository root. These commands create a local
environment on Linux or macOS. On Windows, use `py -3.12 -m venv .venv`
and `.\.venv\Scripts\Activate.ps1` in PowerShell for the first two steps.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sprint --review
python -m unittest discover -s tests -v
```

The demo and tests run offline after installation. They use an in-memory camera
and the included [numerical models](sprint/data/README.md). No account, browser,
GPU or external images are required. These commands have no submission action.

| Command | Expected behavior on synthetic images |
| --- | --- |
| `python -m sprint` | Find the crack near (−390, 109) µm. Select +12 µm in the sweep, collect three fields and print `HOLD` without a Q9 answer. |
| `python -m sprint --review` | Run the same example, then compare all three pairs. The first and third fields support a taper of about 8.9° (0.155 rad). |
| `python -m sprint --sharp` | Use a sharper synthetic array. The automatic path returns about 7° without manual review. |

These are regression examples. They demonstrate the acquisition decisions and
image calculations on generated inputs. The original contest frames, individual
answers, sessions and scores are excluded. The example renderer shares radial
templates with the fitter, so its accuracy cannot establish performance on
independent specimens.

See [measurement logic and camera interface](docs/MEASUREMENTS.md) for the
geometry, focus and review checks, how to use local observations, and the scope
of the reproduction. The Q9 transfer checks use numerical references derived
from [PEEKPerformer/semhunt](sprint/data/README.md#reference-profiles)
under the [MIT license](sprint/data/reference/LICENSE).

## Nine-task practice package

A single decision layer handles nine tasks on a virtual scanning electron microscope. Before acquisition, the official task description establishes what quantity to report. The current frame and instrument readouts determine what to inspect next. A visual operator or model supplies observations about the material, geometric relationships and image quality. Numerical routines convert evidence into candidate stage coordinates, lengths in metres or an angle in radians.

This English edition of v4 accepts English questions, task numbers and official challenge identifiers. It asks for clarification when a description leaves the presence of film uncertain. The translated practice log preserves all 164 historical runs. The language examples and holdout questions are regression checks for the task router. They do not measure microscope performance.

### Run the practice demo and tests

Use the same environment from the repository root.

```bash
python practice/demo_competition.py
python -m unittest discover -s practice -q
```

The demo uses a synthetic disk with a known diameter of 4.961 µm. The agent requests a second detector view, rejects a flagged charging frame and checks a clean rim against the original disk. The candidate is approximately 4.959 µm. The observations, readouts and times are simulated. This example tests the decision interface after the target is found. It requires no account and makes no instrument calls.

### Agent interface

1. Initialize CompetitionAgent with a pre-start task record. The task identifier, title, brief, output format, tolerances and budget must agree. This profile targets the December 2026 event.
2. Bind a single run and request an opening survey proposal constrained by the provided control schema. The integration host owns acquisition, optical alignment and completion checks.
3. Pass each complete native uint16 image and its state to observe. Supply an ROI for track or gap inspection, site identifiers for repeated pillar observations and explicit semantic evidence as described in practice/answer_review.py. The host must pair each fresh frame with the correct session. An optional CaseIndex retrieves same-task, same-phase references without reusing their answers.
4. Inspect next_check or candidate_SI. The module reserves an answer action and monitors elapsed wall time. It never submits. The final operator must verify the current state and evidence.

### Version 4 | Practice evidence and limits

All nine tasks are covered. The full history contains 164 official virtual SEM
practice sessions, with 134/164 first submissions accepted and 150/164 eventually solved.
This includes exploration, changed methods, interactive decisions, and sessions
with no submission. The methods evolved during practice, so these results cannot establish autonomous performance for a single fixed version.
Only a tolerance verdict is available. No exact answer key is provided.

The latest eight Q9 samples (runs 30 through 37) had 8/8 first submissions accepted and 8/8 eventually solved.
All eight used interactive angle selection. Practice retries count toward eventual
success only. Additional images taken before submitting do not count as retries.
The register separates attempts from frames. Generate a local HTML view with
`python showcase/registry.py` in the extracted directory. The page is written
as SEM_Practice_Registry_v5.html one directory above that directory.

### Practice method map

| Tasks | Measurement | Modules under practice/ |
| --- | --- | --- |
| Q1 | Particle center | wide_particle.py, localize.py |
| Q2 | Particle diameter | particle_size.py, diameter_check.py |
| Q3 | Pad crack | pad_crack.py, validation/quick2367.py |
| Q4 and Q5 | Broken track and bridge | validation/quick4.py, validation/quick5.py |
| Q6 and Q7 | Missing layer and unetched extent | validation/quick2367.py |
| Q8 | Particle in the comb gap | validation/automatic8.py, validation/speck8.py |
| Q9 | Pillar taper from vertical | validation/read9.py, validation/narrow9.py, validation/angle_vote.py |

For Q9, narrow9 compares alternative ring widths. The outermost change in brightness
may be an imaging halo. angle_vote compares edge and area estimates on ordinary
bands and can abstain. These diagnostics share pixels. Agreement alone cannot
identify the physical boundary. fast_angle reuses the first three paired views.
Local speed measurements exclude image acquisition, transmission and submission.

The offline demo and tests use packaged or synthetic inputs. The optional vision
review adapter is disabled by default. No microscope connection, automatic submission,
personal key, real practice images or individual submitted answers are included.
The validation scripts for raw-image replay and new archive audits need separate
private inputs. Deidentified outcomes and timing summaries are in results/.
