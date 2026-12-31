# VLM Spatial Reasoning

[![CPU verification](https://github.com/FRANCOIS128/vlm-spatial-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/FRANCOIS128/vlm-spatial-reasoning/actions/workflows/ci.yml)
[![Code license](https://img.shields.io/badge/code-MIT-007B75)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.13-305C99)](pyproject.toml)

What happens when a vision-language model sees the same picture, but the two answer choices trade places? In [Question 012](#inspect-an-answer), Qwen3.5-2B picks B twice. The second time, B means the opposite direction.

**[Inspect an answer](#inspect-an-answer)** · [View Code](src/vlm_spatial/) · [Run locally](#quick-start) · [Photo experiment](docs/transfer.md)

A rank-8 LoRA adapter trained with a fixed answer order on 528 synthetic examples raised the share of answers correct in **both orders** from 41.3% to 95.0% across 100 synthetic questions and three inference seeds. On 206 controlled photographs, the base model already got 202 right in both orders. The adapter got 204.

You can explore the recorded answers on a CPU, inspect individual errors in the local browser or use the FastAPI service. The [training guide](docs/live.md) covers new runs on Apple Silicon. See the [research notes](docs/analysis.md) and [API reference](docs/api.md) for details.

## Quick start

Run from a clone with Python 3.11–3.13 and Make. Installation needs network access.
Replay works offline on CPU and downloads no model or extra data.

```sh
git clone https://github.com/FRANCOIS128/vlm-spatial-reasoning.git
cd vlm-spatial-reasoning
make setup
make reproduce
make demo
```

Open [localhost:8000](http://127.0.0.1:8000/) and stop the server with Ctrl+C.
For a smaller installation, install the base package with `python -m pip install -e .`
in a clean virtual environment, then run `vlm-spatial reproduce` from the checkout.

## Inspect an answer

![Recorded example showing the original image, predicted boxes, two crops and model answers in both orders](assets/demo.png)

On **Question 012**, the marker is to the right of the clamp. Frozen chooses B
twice, even though B changes from right to left. The two adapters change letters
and keep the same direction. Switch to **Question 002** to see why consistency alone
cannot establish correctness. Change the view, base seed or outcome filter to explore
all 100 questions. The charts aggregate every seed and question.

**Recorded results** reads stored trials. **Live inference** accepts uploads and
custom questions, runs local grounding and compares available checkpoints. Missing
live weights produce an availability error. No upload is needed to explore recorded results.

## Synthetic scenes · historical replay

| Direct view | Original | Swapped | Correct in both | Same content |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 78.7% | 59.7% | 41.3% | 44.3% |
| LoRA fixed | 95.0% | 95.0% | 95.0% | 100.0% |
| LoRA shuffled | 94.0% | 95.0% | 94.0% | 99.0% |

[Recomputed scores](results/robustness.csv) · [Paired differences](results/paired.csv) · [Question-level failures](results/cases.csv)

Fixed improved both-order accuracy by **53.7 percentage points** (paired 95% interval
45.2 to 62.1). The 300 matches per model represent three inference seeds on 100
questions from 54 images. The analysis averages within question, then resamples
connected image and question groups 10,000 times. A model can be reliably wrong.
Fixed missed five questions in both orders under every seed.

![Original accuracy, swapped accuracy, joint accuracy and consistency](assets/robustness.png)

**Did visual grounding help?** In the nine-condition frozen comparison, showing a
crop around both objects scored 70.7%. Its advantage over an area-matched crop was
1.0 point (95% interval −0.7 to 3.4). On direction questions the Pair condition
returned B in all 180 trials in each option order. A duplicate full image produced
nearly the same pattern. Thinking reached 91.0% at 25.82 seconds per answer, versus
0.44 seconds for Direct in that session. See [crop controls and latency](docs/analysis.md#crops-and-thinking).

**What changed during training?** The vision tower stayed frozen. Each adapter
trained 8.41 million parameters on 22 object pairs augmented into 528 rows. Four
other pairs supplied 96 validation rows. The first shuffled fit at 1e-4 picked B
on every training row. A lower rate of 1e-5 was selected using synthetic validation.
Both successful adapters scored 95/96 on the same validation inputs. Shuffling
gave no clear advantage here. [Learning curves and failures](docs/analysis.md#fine-tuning-ablations)

## Controlled photographs · new transfer experiment

The [locked protocol](docs/protocol.md) converts every horizontal case from
What'sUp Controlled Images A to a binary question. Each model answered five
variations per photo, giving 3,090 new predictions. Greedy decoding, scene
composition and question mix differ from SpinBench.

| Measure | Frozen | LoRA fixed | LoRA shuffled |
| --- | ---: | ---: | ---: |
| Correct in both option orders, primary | 202/206 | 204/206 | 204/206 |
| Mirror with corrected label | 201/206 | 204/206 | 204/206 |
| Exchange subject and reference | 103/206 | 204/206 | 204/206 |
| All five variations correct | 100/206 | 204/206 | 204/206 |

The primary difference was just **+0.97 points** (95% interval 0.00 to 2.55).
The largest change came from asking about the opposite object. The frozen model
answered A on all 206 reversed questions. Both adapters gave identical predictions
throughout this test. Two photos appear mislabeled. All scores retain the locked
labels. [Photo analysis and label audit](docs/transfer.md) · [Timing and memory](results/efficiency.csv)

![Scores across changes to photos, roles, and prompts](assets/transfer.png)

## System architecture

```mermaid
flowchart LR
    S[SpinBench] --> G[Group and filter scenes]
    G --> T[Mirror, render and label]
    T --> L[Fixed and shuffled LoRA]
    S --> E[Held-out questions]
    E --> B[Frozen localization]
    B --> C[Crop controls]
    C --> Q[MLX inference]
    E --> Q
    L --> Q
    W[What'sUp photos] --> Q
    Q --> R[Per-trial records]
    R --> A[Paired scoring and grouped bootstrap]
    A --> F[CSV, JSON and figures]
    R --> D[FastAPI and browser]
    Q --> D
```

The public archives contain 11,700 historical predictions and 3,090 new calls.
Full checkpoints, private logs and training images stay local. CPU replay checks
hashes and trial completeness, scores the two archives separately and regenerates
the [tables](results/) and [figures](assets/). [Data card](DATA_CARD.md) · [Model card](MODEL_CARD.md)

## Engineering checks and fresh runs

```sh
make smoke
make test
make lint
make audit
make history
```

Use `make serve` to start the same local service as the demo. From another shell:

```sh
curl -fsS http://127.0.0.1:8000/evaluate/swap \
  -H 'Content-Type: application/json' \
  -d '{"sample":{"mode":"recorded","id":"q012","seed":4542,"view":"direct"}}'
```

[OpenAPI](http://127.0.0.1:8000/docs) · [Requests, limits and live inference](docs/api.md)

For new runs on Apple Silicon use the [MLX guide](docs/live.md). It covers pinned
downloads, local reuse, smoke training, full training of both adapters, evaluation,
resume semantics and experiment comparison. Run `make transfer` after training
both variants. The photo protocol was executed with the archived adapters.
The original full fits and 2,700-answer main run are historical. The refactored
training and main evaluation paths were exercised with short runs. Full training
from scratch may produce different weights and measurements.

| Location | Responsibility |
| --- | --- |
| [data and grounding](src/vlm_spatial/data/) · [geometry](src/vlm_spatial/grounding/) | Pinned downloads, split isolation, synthetic generation and projected boxes |
| [training](src/vlm_spatial/training/) · [inference](src/vlm_spatial/inference/) | MLX-VLM adaptation, checkpoint loading, scheduled calls and recovery |
| [evaluation](src/vlm_spatial/evaluation/) · [statistics](src/vlm_spatial/statistics/) | Historical trial validation, reverse pairs and clustered inference |
| [transfer](src/vlm_spatial/transfer.py) · [photo analysis](src/vlm_spatial/photo_report.py) | External cohort selection, interventions and efficiency |
| [serving](src/vlm_spatial/serving/) · [tracking](src/vlm_spatial/tracking.py) | Shared model interface, browser, HTTP API and local run records |
| [tests](tests/) · [CI](.github/workflows/ci.yml) | CPU-only unit, integration and regression checks |

## Limits and next experiments

Training and historical evaluation share an image generator. Leakage checks cannot
exclude the same room viewed from another camera. The localizer filter favors
easier pairs. The photo test uses few backgrounds and three furniture references.
Each variant has a single training seed. None of these experiments establishes a
general gain in spatial reasoning. Replicating across fits, varying relative object
size, and separating letter identity from position are the next useful controls.

## References and reuse

- [Zhang et al., SpinBench](https://arxiv.org/abs/2509.25390) and [Kamath et al., What'sUp](https://github.com/amitakamath/whatsup_vlms).
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) and [Hu et al., LoRA](https://arxiv.org/abs/2106.09685).

Use [CITATION.cff](CITATION.cff) to cite this software. Original code is
[MIT licensed](LICENSE). See [NOTICE.md](NOTICE.md) for data, model and dependency terms.
