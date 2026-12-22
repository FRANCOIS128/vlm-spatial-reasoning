# What the option swap reveals

On 100 left/right questions from SpinBench, the frozen model answered 236 of 300
Direct trials correctly. Only 124 of those answers remained correct after swapping the
choices. The image and the question stayed fixed.

This page analyzes the **historical synthetic-scene experiments**. See the
[separate transfer protocol](protocol.md) for the test on photographs.

![Grouped chart of Direct scores across both option orders](../assets/robustness.png)

## Count the four outcomes separately

A trial pairs one question and one base seed. The evaluation contains 100 questions,
54 images and three repeated inference seeds. Each matched trial yields two responses,
one per order. A response of A before the swap and B after it names the **same**
choice. Two responses of B name **different** choices.

| Direct view | Both correct | Original only | Swapped only | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Frozen | 124 | 112 | 55 | 9 |
| LoRA fixed | 285 | 0 | 0 | 15 |
| LoRA shuffled | 282 | 0 | 3 | 15 |

All responses in these follow-up runs were valid. With two choices, being wrong twice
also means selecting the same content twice. Thus frozen consistency is (124 + 9) / 300,
or 44.3%. Fixed consistency reaches 100% even though 15 trials are consistently wrong.
An invalid response cannot earn credit for consistency or correctness.

### Paired effects

| Direct, fixed minus frozen | Difference (pp) | Grouped 95% interval (pp) |
| --- | ---: | ---: |
| Original accuracy | +16.3 | +9.4 to +22.4 |
| Swapped accuracy | +35.3 | +28.1 to +42.7 |
| Both orders correct | +53.7 | +45.2 to +62.1 |
| Same content | +55.7 | +47.1 to +64.3 |

The most informative change is the gain in both-order accuracy. Fixed recovered 161
matched trials on this measure and lost none. For original accuracy alone, the corresponding
counts are 55 recoveries and six regressions. These are matches across model runs, with
additional correlation among questions about the same scene.

For each contrast, compute first minus second on the same question, seed and outcome.
Average the three differences for each question. Connect questions transitively by image or
base question ID, then draw 54 groups with replacement 10,000 times using seed 4542.
Each draw divides the sum of its sampled question means by the number of sampled questions,
so larger groups retain their weight. The interval uses the 2.5th and 97.5th percentiles.
The code preserves lexical source-ID order to match the original random draws.

These intervals describe uncertainty across sampled groups, conditional on these checkpoints,
prompts and decoding settings. Each adapter was trained once. No adjustment was made for
multiple comparisons. A zero-width interval means the observed paired outcomes were
identical across groups. It cannot establish equivalence on unseen scenes.

[Per-model scores](../results/robustness.csv) · [Paired comparisons](../results/paired.csv) ·
[Per-question cases](../results/cases.csv)

## Where the frozen model fails

The original order favors B. It is correct for 62 of the 100 questions, including 41 of
the 60 relation questions. Swapping the choices makes B correct for only 19 relation
questions. For object-choice questions, A and B name objects rather than directions.

![Counts of B answers by view and order, compared with correct counts](../assets/bias.png)

Frozen Pair returned B on all 180 relation trials in **each** order. The duplicate-image
control returned B on 178 and 180. Direct preserved answer content in 51/180 relation
trials and 82/120 object-choice trials. On Fixed Direct, the corresponding counts were
180/180 and 120/120. Returning B became less frequent after swapping, from 120 to 60
relation trials. The corresponding correct B counts are 123 and 57.

A second copy of the image reproduces most of the behavior seen with crops. This weakens
a crop-specific explanation. Both the image count and prompt change between the one-
and two-image conditions. The letter B always appears second, so these observations
cannot separate a letter preference from a position preference.

[Accuracy and answer distribution by type](../results/by_type.csv) ·
[Paired swap results by type](../results/swap_by_type.csv)

## Crops and thinking

![Frozen accuracy and grouped intervals for nine conditions](../assets/accuracy.png)

The original frozen comparison used nine conditions. Direct and Thinking see the original
image only. Target, Expanded and Pair add a crop around the target, a wider target crop
and a crop around both predicted boxes, respectively. The area-matched control keeps
Pair's dimensions while centering on the target where possible. Three diagnostics shift
the target box right by up to 15% of image width, then rebuild the crop.

| Paired comparison | Difference (pp) | 95% interval (pp) |
| --- | ---: | ---: |
| Thinking − Direct | +12.3 | +8.1 to +16.8 |
| Pair − Direct | −8.0 | −16.5 to +0.7 |
| Pair − Expanded | +2.7 | +0.3 to +5.8 |
| Pair − Area matched | +1.0 | −0.7 to +3.4 |
| Pair − Duplicate, follow-up | +1.0 | −0.7 to +3.4 |

Pair retained the entire predicted reference box on 99 questions, versus 27 for the
area-matched control. One missing localization forced a full-image fallback. Coverage
measures overlap with model predictions. No ground-truth boxes were available to verify
localization accuracy. Pair's small advantage over Expanded does not isolate the value of
showing both objects. The matched-size control gives no clear evidence of a benefit.

![A comparison of measured answer calls and estimated serial latency](../assets/latency.png)

A historical call includes prompt preparation, image preprocessing, prefill and decoding.
The serial estimate adds one localization call and one crop render for auxiliary crops.
Actual runs cached boxes. The 14 unfinished Thinking answers count as incorrect. The
two reported throughput columns divide calls or generated tokens by the sum of recorded
call durations. Neither includes model loading or file I/O.

The follow-up repeated Direct and Pair, obtaining the same final letters in 600/600
trials. Timing varied across sessions. For example, frozen Direct averaged 0.44 seconds
in the original comparison and 0.26 seconds in the follow-up. Use measurements from
the same session when interpreting relative costs.

[Main conditions](../results/main.csv) · [Box coverage](../results/coverage.csv) ·
[All sessions](../results/sessions.csv)

## Fine-tuning ablations

![Training loss traces and both-order accuracy at two learning rates](../assets/ablation.png)

Other SpinBench tasks supplied 26 retained image/object pairs. The historical localization
filter treated an exact tie in predicted box centers as a right-side prediction, retaining
one tied pair. Labels came from stored projected object centers. Splitting before
augmentation gave 22 training pairs and four validation pairs. Four question forms,
two image orientations and three views yield 24 rows per pair, or 528 training and
96 validation rows per variant. The fixed training labels are already balanced.
Shuffling changes the order for a random subset of prompts and adjusts the answer.

At a learning rate of 1e-4, the shuffled adapter answered B on all 528 training
examples in a greedy diagnostic. Fixed also performed poorly, though it answered B
on only 173 of its 528 examples. At 1e-5, both adapters answered 95/96 examples
correctly in the same shuffled-order validation check. This check scores generated
letters. The trainer's token-level loss uses each variant's own validation order.

Shuffled minus fixed on Direct was −1.0 pp in original accuracy (−3.1 to 0.0)
and 0.0 pp on the swapped order. The comparison offers little evidence that shuffling
helps here. The follow-ups were exploratory, and the evaluation split had already
been used to diagnose the original failures. A separate photo protocol tests transfer.

The trainer reported 8,409,600 trainable parameters against a leaf-module count of
2,213,241,088. The historical table preserves this convention in
`trainer_total_params` and `trainer_trainable_pct`. Inspecting the full MLX parameter
tree gives 2,213,241,664 frozen parameters and 2,221,651,264 including the adapter.
The leaf-module calculation omits parameters attached to parent modules.
Both conventions round to 0.38% at two decimal places.

The fixed and shuffled 1e-5 runs took 1,393 and 1,409 wall-clock seconds, respectively.
The reported memory peaks of about 5.87 GB refer to MLX's allocation counter.
Each adapter file occupied 33,684,820 bytes. Training throughput includes validation
and process startup in the wall-clock denominator.

[Run metadata](../results/training.csv) · [Loss traces](../results/losses.csv) ·
[Generation checks](../results/synthetic_checks.csv)

## Reverse roles and persistent errors

Fourteen pairs ask about the same two objects in opposite directions in a single image.
Matching uses object names and the image ID before inspecting labels. A pair counts as
correct only if both responses are correct at the same base seed. An opposite but
incorrect pair still counts toward reversal consistency.

| Original order | Both correct / 42 | Opposite answers / 42 |
| --- | ---: | ---: |
| Frozen Direct | 23 | 25 |
| Frozen Thinking | 36 | 36 |
| Frozen Pair | 0 | 0 |
| LoRA fixed Direct | 39 | 39 |
| LoRA shuffled Direct | 39 | 39 |

The same five questions account for all 15 consistently wrong Fixed Direct trials.
They come from just three images. The displayed predictions compare the first named
object to the second. Boxes are included for inspection only. Direct receives the
full image without overlays.

![Three SpinBench scenes illustrating persistent Direct failures](../assets/failures.png)

For example, in 219_1 the localization for the pitcher base falls at the left edge,
while the dataset says the object lies to the right of the mustard bottle. This is a
reason to inspect object identity and visibility before attributing every failure
to a directional reasoning error. The frozen localizer and the Direct answer are
separate model calls. Their agreement cannot establish a causal mechanism.

[Reverse results](../results/reverse.csv) · [Trial details in original option space](../results/reverse_trials.csv) ·
[SpinBench examples and attribution](../DATA_CARD.md)

## Evidence and reproducibility

The [portable archive](../data/recorded/) contains 2,700 main predictions, 1,800 frozen
follow-up predictions and 7,200 predictions from four adapters. All six original prediction
files matched byte-for-byte across the two historical copies. The public export keeps
final letters, termination states, inference seeds, call times, token counts and peak
memory. It omits reasoning traces, raw logs and training examples. The 14 truncated
responses have an empty final field and a length termination. All other rows have
an unambiguous A or B. The original JSONL hashes are in
[provenance.json](../data/recorded/provenance.json).

CPU replay verifies the [SHA-256 manifest](../data/recorded/sha256.json), checks every
crop rectangle against the saved boxes, enforces exactly one prediction per expected
trial and scores against a separate label file. Historical training traces and synthetic
check counts are exported summaries. Replaying the evaluation does not run training.
The [exporter](../scripts/export_history.py) documents the conversion for researchers
with access to the original run directories.

In [cases.csv](../results/cases.csv), `*_both` and `*_consistent` count Direct outcomes
over three seeds. The `*_correct` column counts correct answers across all 18 follow-up
responses for a question and model. In [paired.csv](../results/paired.csv), each
difference is first minus second in percentage points, and `helped` and `harmed` count
matched question–seed outcomes. In [sessions.csv](../results/sessions.csv),
`content_B` maps the response back to the original B choice.
