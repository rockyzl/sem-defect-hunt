# Optional visual review for SEM practice

Use image crops to check whether a vision model can flag structures that the local method misses. Look for a break across the entire track on Q4, contact with both wires on Q5 and particles near comb tips on Q8. For Q9, ask only whether the top and base of a pillar are distinguishable. A second reading of the same image cannot independently validate the sidewall angle.

## Preview a crop

Run these commands from the package root. Replace `detail.png` with a raw 1024 × 768 grayscale PNG. Measure x and y from the top left of the original frame. Use the local method's first choice for candidate A. You can supply up to two additional `--center` pairs. Recenter the image if any crop extends beyond a frame boundary.

```sh
python -B -m unittest practice.test_vision_review -v
python -B -m practice.vision_review 4 detail.png --center 512 384
```

The default command previews crops locally. Sending a practice image requires permission and a separate model account. To opt into a paid call, supply `OPENAI_API_KEY` through the environment and set `VISION_MODEL` to a model ID that supports images and structured outputs.

```sh
python -B -m practice.vision_review 4 detail.png --center 512 384 --send --model "$VISION_MODEL" --timeout 2
```

To evaluate a second opinion, call `practice.vision_review.shadow` after `CompetitionAgent.observe`. Use the same frame and task as the observation. This can run in a separate thread while the main process continues. Use the result for retrospective analysis only.

```python
from practice.vision_review import shadow

report = shadow(4, frame_uint16, [(512, 384)], observation=agent_output)
```

With sending enabled, the adapter sends a fixed task prompt, candidate identifiers and re-encoded 8-bit grayscale crops to the OpenAI Responses API. Crops measure 256 × 256 pixels for Q4, Q5 and Q8 and 512 × 512 pixels for the other tasks. The request sets `store=False`. It excludes filenames, original image metadata, practice answers, operator identity, SEM credentials and instrument state. The only credential passed to the child process is the separate model key.

The response must select a supplied candidate identifier, `hold` or `recapture`. The model cannot change acceptance criteria, numerical candidates, instrument state or submission permissions. If the request fails or times out, the adapter records the status with no selection and makes no retry. The default two seconds cover cropping and the network request. The adapter terminates the request process at timeout. Starting and reaping it may add overhead. The remote service may still complete and bill the request.

## Measure the benefit

Keep specimens, candidates and crops fixed. Record the first local choice before a blinded model review. Count both incorrect first answers that the model caught and correct ones it would have blocked. Track the timeout rate, median latency and 95th percentile. A verdict applies only to the answer actually submitted. Independently verify any alternative candidate before using it to justify a workflow change.

A single process ran 50 offline trials on random 16-bit arrays with seed 9. Preparing and serializing one candidate took a median of 3.58 ms on Q4 and 17.36 ms on Q9. The corresponding 95th percentiles were 4.79 ms and 31.98 ms. The trial excluded model inference, network transfer, SEM acquisition and submission. Live accuracy, latency and cost remain unmeasured.
