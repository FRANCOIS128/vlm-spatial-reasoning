# Model card

## Scope and artifacts

A study of viewer-relative left/right answers from
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc).
The original unquantized checkpoint is loaded through MLX-VLM with remote code disabled.
The [asset lock](configs/models/qwen.yaml) identifies every required file by SHA-256.
The release distributes code, final predictions, diagnostic measurements and
[checkpoint fingerprints](results/training.csv). It excludes base and adapter weights.

## Adaptation

Language-side LoRA adds 8,409,600 trainable parameters. The vision tower stays frozen.
Both runs use rank 8, alpha 16, zero dropout, AdamW, batch size 1, gradient checkpointing,
two epochs and completion-only loss. The [default](configs/training/lora.yaml) is
1e-5. The fixed variant retains the option mapping for each template. The shuffled
variant occasionally exchanges the choices and transforms the target letter.

The historical 1e-4 shuffled fit picked B for every training example. The fixed fit
also performed poorly, but used both letters. The lower rate was chosen following a
failed run and synthetic validation. Each successful adapter answered 95/96 on the
same shuffled validation prompts. Four underlying pairs limit the strength of this check.
Only one training seed was used per fit.

## Evaluation and use

| Endpoint | Frozen | Fixed | Shuffled |
| --- | ---:| ---:| ---:|
| SpinBench Direct, both orders | 124/300 | 285/300 | 282/300 |
| What'sUp, both orders | 202/206 | 204/206 | 204/206 |
| What'sUp, subject and reference reversed | 103/206 | 204/206 | 204/206 |

[Historical analysis](docs/analysis.md) · [Transfer results](docs/transfer.md) ·
[Live instructions](docs/live.md) · [Serving contract](docs/api.md)

The base model localizes objects independently of the answer model. Its boxes can be
ambiguous, missing or wrong. An extra crop changes the prompt and image count together.
A consistent answer may be wrong in both orders. Greedy photo probes differ from the
sampled SpinBench evaluation. A new fit or different hardware may change predictions.
No calibration, general-purpose spatial competence or suitability for navigation,
robot control or safety-critical decisions has been established.

The recorded browser uses saved trials. Live mode requires a local Apple Silicon
runtime and user-supplied trusted checkpoints. The [Qwen license](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/LICENSE)
and [data notices](NOTICE.md) apply separately.
