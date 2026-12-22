# Fresh inference and fine-tuning

Use these recipes to produce **new runs**. To check the published numbers without loading
a model, run `make reproduce` instead. All commands below assume a checkout at the repository
root. Keep private artifacts under `.local/` and the execution ledger under `runs/`.

## Set up on Apple Silicon

The reference machine was an M3 Pro with 18 GB unified memory. Use native arm64 Python
3.12 and a local session that can access Metal. Run one MLX process at a time. Close the
live demo before training. The [asset lock](../configs/models/qwen.yaml) pins SpinBench
and unquantized Qwen3.5-2B by revision and file digest.

```sh
make setup-mlx PYTHON=python3.12
make prepare
```

The first preparation downloads around 4.6 GB of model files and 150 MB of dataset
files. It validates the downloads before installing them. A local cache skips future
downloads. `make prepare ARGS=--data-only` reconstructs just the benchmark splits.
If you already have an offline snapshot, use the following layout and command.

```text
snapshot/
  data/raw/test.jsonl
  data/raw/images.zip
  models/Qwen3.5-2B/        # files listed in the lock
```

```sh
make prepare ARGS="--source snapshot"
```

An optional historical `data/train/localization.jsonl` in that snapshot is accepted
only after a SHA-256 check, pair-by-pair identity checks and re-parsing the raw boxes.
It lets `--training --source snapshot` regenerate the historical synthetic examples
without a new localization pass. Later preparations can reuse the verified archive
under `.local/data/train/locations/` while the model revision and prompt match.
With a clean cache and no archive, the frozen model predicts boxes locally. Live
predictions use separate caches for each model, prompt, inference implementation
and runtime version combination. The historical adapters are excluded from the release.

## Run a small end-to-end check

```sh
make evaluate ARGS=--smoke
make prepare ARGS=--training
make train VARIANT=fixed ARGS=--smoke
make evaluate ARGS="--suite validation --smoke --adapter .local/smoke/adapters/fixed"
make evaluate ARGS="--suite swap --smoke --adapter .local/smoke/adapters/fixed"
```

The first command runs the nine settings on one development question and one seed.
Thinking can generate up to 2,048 tokens. Training preparation still needs all candidate
pairs to enforce split isolation. Smoke training runs two updates and uses two validation
examples. The trained weights go under `.local/smoke/`, separate from full adapters.
Smoke checks are for the software path. Their accuracy has no research interpretation.

## Train both variants

```sh
make prepare ARGS=--training
make train VARIANT=fixed
make train VARIANT=shuffled
make evaluate ARGS="--suite validation --adapter .local/adapters/fixed"
make evaluate ARGS="--suite validation --adapter .local/adapters/shuffled"
```

1. Use the other two spatial tasks to construct candidate pairs. Exclude byte-identical
   images and shared named object centres across the entire left/right category.
   The minimum horizontal separation of 53 px came from that category. This design
   uses held-out category geometry and cannot establish out-of-domain generalization.
2. Compare projected centre order with the frozen model's predicted box-centre order.
   The historical filter used a strict less-than comparison. It retained one tied
   prediction as “target is not left.” Twenty-six of 34 candidate pairs survived,
   favoring examples compatible with this localizer. Fresh localizations may differ.
3. Keep pairs linked by a shared image hash or named centre together. Split the retained
   pairs before augmentation. Render two orientations, four question templates and three
   views per pair. Mirroring reverses every correct letter and reflects each box.
4. Fixed uses the template order. Shuffled randomly swaps choices and updates the label
   once per question and orientation, applying that decision to all three views.
   The [training configuration](../configs/training/lora.yaml) sets rank 8, alpha 16,
   dropout 0, a learning rate of 1e-5 and two epochs. Both runs use AdamW, batch size
   one, completion-only loss, gradient checkpointing and a frozen vision tower.
5. The trainer logs token-level validation loss for each variant's own option order.
   The validation **generation** suite then asks both models the same shuffled validation
   prompts, using greedy decoding with an eight-token cap. Its accuracy measures parsed
   final letters. Keep the benchmark split out of hyperparameter selection.

Use another `--root` for a different training configuration. The two original 1e-4 runs
had poor both-order accuracy. See [training diagnostics](analysis.md#fine-tuning-ablations)
for the distinction between the two failures.

## Run the full benchmark

```sh
make evaluate
make evaluate ARGS="--suite swap"
make evaluate ARGS="--suite swap --adapter .local/adapters/fixed"
make evaluate ARGS="--suite swap --adapter .local/adapters/shuffled"
```

The main suite schedules 2,700 answers. Each swap suite schedules 1,800 answers across
Direct, Pair and Duplicate in both orders. Frozen localization is shared by original,
swapped and adapted calls. Missing or invalid boxes trigger the same full-image
auxiliary view across crop policies. The duplicate view uses the full frame on
a white 256 × 256 canvas. No ground-truth coordinates enter the language prompt.

Use seed 4542 plus question position for localization and base seeds 4542, 5542 and
6542 plus position for answers. Rotate the order of conditions with question position.
Warm-ups are excluded. The original protocol uses temperature 0.6, top-p 0.95, top-k 20
and presence penalty 1.5. A single uppercase A or B with an optional period is valid
after removing stop tokens. Thinking requires a closed reasoning block. Invalid answers
count as wrong. The [photo protocol](protocol.md) uses different decoding settings.

Each run writes per-job files, a label-free predictions file, scored records and
`summary.json` under `.local/evaluation/<suite>/<model>/` or a supplied `--output`
directory. The scoring pass checks completeness before opening benchmark labels.
Accuracy intervals use 10,000 grouped resamples with repeated seeds averaged within
question. Swap summaries include joint accuracy and consistency after mapping the letter
back to its initial meaning.

## Timing, recovery and comparisons

- Model load time excludes imports and asset verification. Prediction records separate
  reading and rendering views, prompt and tensor preparation, generation, and parsing.
  `seconds` sums the last three stages. The MLX peak counter measures allocator memory
  in decimal GB. Hardware load and synchronization can affect measurements.
- Rerun an interrupted evaluation with identical options. The runner verifies run
  identity and cached job checksums and computes missing predictions. Use a fresh
  output directory for a separate replicate.
- Training preserves numbered attempts, step losses, validation metrics and checkpoints
  under `.local/adapters/<variant>/`. Use `make train VARIANT=fixed ARGS=--resume`
  for an interrupted fixed run. MLX-VLM reloads adapter weights only. The optimizer
  and data iterator restart, and the remaining update count is reduced by the saved
  step count. With no complete intermediate checkpoint training restarts from scratch.
  Treat a resumed fit as a distinct trajectory. A completed run is reused only after
  checking its identity and final adapter files.
- `make history` lists CLI invocations. Use `.venv/bin/vlm-spatial compare` with two or
  more run IDs and `--export runs/comparison.csv` for a table, or a JSON filename to
  include full configuration and environment records.
