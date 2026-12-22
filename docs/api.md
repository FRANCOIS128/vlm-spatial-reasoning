# Inspect one prediction at a time

From the checkout root, run `make setup` and then `make demo`. Open
`http://127.0.0.1:8000/`. The same process serves the browser and the API.
`make serve` is an alias. Use `make demo PORT=8080` to change the local port.

## Reading a saved trial

Start with **Recorded results**, Question 012, Direct and seed 4542. The original
question asks about a marker and a clamp. In the first column, B means right.
In the second column, B means left. The frozen model chose B twice, so it changed
its answer. Both adapters chose B and then A, preserving the correct relation.
**Swap options** puts the swapped column first. It only changes the display.

- Expand **Original question** to see the dataset wording behind the short relation
  question. For object choices, target and reference denote the original A and B.
- Toggle **Predicted boxes** to inspect the image without annotations. A blue solid
  box marks the target and an orange dashed box marks the reference. Both are
  predictions. An incomplete detection triggers the full-frame fallback.
- **Direct** uses only the original. **Pair crop** adds the crop enclosing both
  detections. **Duplicate** adds the original on the same square canvas. The target
  crop is a visual reference in all three views.
- **Fixed recovered** selects questions where the fixed adapter was correct twice
  and the frozen model missed at least one order. **Fixed failed** selects at least
  one error by that adapter. Try Question 002, Pair crop, seed 5542 to see a
  consistent pair of wrong answers.
- The table and outcome filter use one base seed. The bars always average over
  every question and all three base seeds for the selected view. A seed repeats
  a question. It does not add an independent sample.

The browser and recorded API work offline once dependencies are installed.
They load the checked [follow-up records](../data/recorded/) into memory.
The JSON schema is available at `/openapi.json`. FastAPI's optional interactive
documentation at `/docs` uses externally hosted Swagger UI assets.

## Call the service

Run these commands in a second shell while the server is listening.

```sh
url=http://127.0.0.1:8000
curl -fsS "$url/health"
curl -fsS "$url/models"
curl -fsS "$url/examples?view=pair&seed=5542"
curl -fsS "$url/predict" -H 'Content-Type: application/json' \
  -d '{"sample":{"mode":"recorded","id":"q012"},"model":"fixed","swapped":true}'
curl -fsS "$url/compare" -H 'Content-Type: application/json' \
  -d '{"sample":{"mode":"recorded","id":"q012"},"models":["frozen","fixed"]}'
curl -fsS "$url/evaluate/swap" -H 'Content-Type: application/json' \
  -d '{"sample":{"mode":"recorded","id":"q012","seed":4542,"view":"direct"}}'
```

| Route | Response |
| --- | --- |
| GET `/health` | Archive availability, example count and local model prerequisites |
| GET `/models` | Supported recorded models and per-model live availability |
| GET `/examples` | Question IDs, original source IDs and outcomes for one view and base seed |
| GET `/examples/q012/image?crop=pair` | PNG of the original, target or pair view |
| GET `/figures` | Available plot names. Fetch an image at `/figures/{name}`. |
| POST `/predict` | One model, one order. Defaults to frozen, original. |
| POST `/compare` | Selected models in one order |
| POST `/evaluate/swap` | Both orders for each selected model and per-model content consistency |

The two multi-model routes default to `frozen`, `fixed` and `shuffled`.
Each prediction includes the model's letter, the content it selects in that
order, elapsed answer seconds, and correctness. The top-level `answer` and
`choices` always use the original order. Invalid generations have null content,
count as incorrect when scored, and cannot form a consistent pair. Timings
exclude loading, localization, crop generation and HTTP overhead. Image geometry
uses pixel coordinates `[left, top, right, bottom]` from the upper-left corner.

## Run a live probe

Follow [the Apple Silicon setup](live.md) for the model and optional adapters.
Restart the server from that Python environment after preparing the files.
The defaults are `.local/model`, `.local/adapters/fixed` and
`.local/adapters/shuffled`. Override them with `VLM_MODEL`, `VLM_FIXED` and
`VLM_SHUFFLED` before starting the server. Use trusted, compatible local
checkpoints. The user assigning an override is responsible for the variant label.
The service never downloads weights.

In **Live inference**, select a still image or reuse the current recorded image.
Provide two object names and optionally your own left/right question without
choices. Supplying the correct direction enables scoring. Leave it unknown
to compare content only. A preset creates a fresh relation question even when
the original study asked for an object name. Edit the answer key if you change
the task. For a live HTTP request with the frozen model, run the following from
the checkout root.

```sh
.venv/bin/python - <<'PY'
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

sample = {
    "mode": "live",
    "image": base64.b64encode(Path("data/recorded/images/i012.png").read_bytes()).decode(),
    "target": "large marker",
    "reference": "large clamp",
    "answer": "B",
}
request = Request("http://127.0.0.1:8000/evaluate/swap",
                  data=json.dumps({"sample": sample, "models": ["frozen"]}).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    print(json.load(response)["predictions"])
PY
```

Live inputs accept base64-encoded JPEG or PNG bytes without a data URL prefix.
A means left in the original order. Only the scorer receives the optional answer
key. All models share the same frozen localization. Live calls use the requested
seed directly (default 4542) and cap answers at eight tokens. The recorded study
used question-dependent seed offsets and a longer answer budget. Use the
[full evaluation](live.md#run-the-full-benchmark) for comparable runs.

## Resource limits

This is a loopback research server without authentication. Keep it local and use
one worker. The server retains one model at a time and serializes MLX operations.
It keeps uploads in memory for the request and omits their bytes from validation
errors. The upload limit is 5 MiB, 4 million pixels and 4096 pixels per side.
The browser previews live crops locally. The model uses the shared Pillow renderer.

| HTTP status | Meaning |
| --- | --- |
| 404 | Unknown question, seed or missing recorded trial |
| 411 | POST body has no usable Content-Length |
| 413 | Body or image exceeds the size limit |
| 415 | Unsupported media or invalid image |
| 422 | Invalid fields, choices or base64 |
| 429 | Another live call is in progress. Retry after it finishes. |
| 503 | Live runtime unavailable, failed to load or could not generate |

Availability checks inspect files and dependencies before allocating weights.
The first live call verifies the base checkpoint and attempts to load MLX. A failed
load marks the model unavailable until restart. An unavailable live request never
falls back to archived answers.
