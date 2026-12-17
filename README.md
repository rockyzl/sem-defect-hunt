# SciencesLoop | SEM Defect Hunt

**Hackathon problem 3.2 · Offline decision and evaluation package · December 17, 2026**

A single decision layer handles nine tasks on a virtual scanning electron microscope. Before acquisition, the official task description establishes what quantity to report. The current frame and instrument readouts determine what to inspect next. A visual operator or model supplies observations about the material, geometric relationships and image quality. Numerical routines convert evidence into candidate stage coordinates, lengths in metres or an angle in radians.

This English edition of v4 accepts English questions, task numbers and official challenge identifiers. It asks for clarification when a description leaves the presence of film uncertain. The translated practice log preserves all 164 historical runs. The language examples and holdout questions are regression checks for the task router. They do not measure microscope performance.

## Quick start

Use Python 3.12 with the packages in requirements.txt. From the extracted directory run

```bash
python -m pip install -r requirements.txt
python practice/demo_competition.py
python -m unittest discover -s practice -q
```

The demo uses a synthetic disk with a known diameter of 4.961 µm. The agent requests a second detector view, rejects a flagged charging frame and checks a clean rim against the original disk. The candidate is approximately 4.959 µm. The observations, readouts and times are simulated. This example tests the decision interface after the target is found. It requires no account and makes no instrument calls.

## Agent interface

1. Initialize CompetitionAgent with a pre-start task record. The task identifier, title, brief, output format, tolerances and budget must agree. This profile targets the December 2026 event.
2. Bind a single run and request an opening survey proposal constrained by the provided control schema. The integration host owns acquisition, optical alignment and completion checks.
3. Pass each complete native uint16 image and its state to observe. Supply an ROI for track or gap inspection, site identifiers for repeated pillar observations and explicit semantic evidence as described in practice/answer_review.py. The host must pair each fresh frame with the correct session. An optional CaseIndex retrieves same-task, same-phase references without reusing their answers.
4. Inspect next_check or candidate_SI. The module reserves an answer action and monitors elapsed wall time. It never submits. The final operator must verify the current state and evidence.

## Version 4 | Practice evidence and limits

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

## Method map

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
