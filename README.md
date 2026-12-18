# SEM Defect Hunt

**SciencesLoop · MicHack 3 · Challenge 3.2 · Virtual scanning electron microscopy**

We found the particle. The image was too blurry to show the gaps on either side, so the answer failed. That practice run changed the question we asked before each measurement. **What does the next image need to show?**

[![Watch the 1 minute 56 second SciencesLoop film on YouTube. A simulated nanopillar viewed from above has a bright ring around its edge.](docs/media/sem-defect-hunt.jpg)](https://youtu.be/1-H7cERumm8)

**[Watch the film · 1:56](https://youtu.be/1-H7cERumm8)** · **[Try the interactive measurement](https://sciencesloop.com/agent/sem-defect-hunt/)** · [Two-page summary](docs/sem-defect-hunt.pdf) · [Run the demo](#quick-start) · [Submission branch](https://github.com/rockyzl/sem-defect-hunt/tree/submission)

## Two images, two decisions

| In the film | What we looked for | Why the view changed |
| --- | --- | --- |
| [A particle between metal fingers · 0:52](https://youtu.be/1-H7cERumm8?t=52) | A sharp edge and a clear gap on both sides | We zoomed in to check that the particle was separate from the metal. |
| [A nanopillar array · 1:01](https://youtu.be/1-H7cERumm8?t=61) | A repeatable brightness profile across the ring | We zoomed out to average many pillars and compared the profile with simulated references at different angles and blur levels. |

In the [local replay](https://sciencesloop.com/agent/sem-defect-hunt/#pillar), we saved a **12.6°** estimate from vertical before revealing the **12.7°** simulated angle. This is a single simulated specimen. The replay illustrates the calibration method in the film.

On December 17, 2026, SciencesLoop was **third on the [team leaderboard](https://virtual-sem-hackathon.bracara-photonics.com/leaderboard?competition=sem-defect-hunt) with 8,843.95 points**. This dated snapshot combines the team's best score for each of nine tasks. The [project summary](docs/sem-defect-hunt.pdf) also records a single scored run separately.

## Quick start

**Looking for the crack and pillar examples?** The [measurement edition on the submission branch](https://github.com/rockyzl/sem-defect-hunt/tree/submission#run-the-final-measurements) includes the Q3 and Q9 code, calibration tables and an offline camera. From that checkout, after installing the requirements, run `python -m sprint --review`. It first holds the angle for review, then compares the existing fields. We checked [revision 36e877c](https://github.com/rockyzl/sem-defect-hunt/tree/36e877c07807440d7f721dc18f39f605b3f4da3c) and its 15 measurement tests. That synthetic example uses different pillars from the film. See the [model provenance and reference profiles](https://github.com/rockyzl/sem-defect-hunt/blob/36e877c07807440d7f721dc18f39f605b3f4da3c/sprint/data/README.md).

### Disk example on the default branch

The public v4 package demonstrates the decision and review steps offline. To reproduce the synthetic disk example, use Python 3.12 in a fresh environment and run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python practice/demo_competition.py
python -m unittest discover -s practice -q
```

The demo uses a synthetic disk with a known diameter of 4.961 µm. The agent requests a second detector view, rejects a flagged charging frame and checks a clean rim against the original disk. The candidate is approximately 4.959 µm. The observations, readouts and times are simulated. This example tests the decision interface after the target is found. It requires no account and makes no instrument calls.

We verified the demo and all 281 tests on [revision 2fe571f](https://github.com/rockyzl/sem-defect-hunt/tree/2fe571f3e9f557b4372c162c8e320cb717c7c13e). The test suite checks software behaviour. The full local pillar simulator and the live competition controller are separate from this package.

## Agent interface

A single decision layer handles nine tasks on a virtual scanning electron microscope. Before acquisition, the official task description establishes what quantity to report. The current frame and instrument readouts determine what to inspect next. A visual operator or model supplies observations about the material, geometric relationships and image quality. Numerical routines convert evidence into candidate stage coordinates, lengths in metres or an angle in radians.

This English edition of v4 accepts English questions, task numbers and official challenge identifiers. It asks for clarification when a description leaves the presence of film uncertain. The translated practice log preserves all 164 historical runs. The language examples and holdout questions are regression checks for the task router. They do not measure microscope performance.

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

## Credits

Lu Zhang built the SciencesLoop entry during MicHack 3. Diogo Aguiam and Joana Santos at INL created the [Virtual SEM](https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=sem-defect-hunt). SciencesLoop recorded the practice scans and generated the local references. We compared methods with [Brenden Ferland's semhunt](https://github.com/PEEKPerformer/semhunt) and [Bearoscopes](https://github.com/sri-tella/Bearoscopes). OpenAI ChatGPT and Codex assisted with code, review and film production. The narration uses [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M).
