# When the question changes direction

The synthetic experiment exposed a preference for one answer letter. On photographs
the more striking failure appears when the **reference becomes the subject**.
Take a photo of a scarf and an armchair. If the scarf is to the right of the
armchair, the armchair must be to the left of the scarf. Answering one wording
correctly does not guarantee the other.

This is a new run using the original trained adapters. All 206 horizontal photographs
in the pinned test file were included. The [protocol](protocol.md) and asset hashes
were frozen locally before inference. The combined run has 3,090 measured calls
and three additional warm-ups. It does not reproduce the original four-caption
What'sUp benchmark.

![Photograph intervention scores and grouped confidence intervals](../assets/transfer.png)

| Successful predictions | Frozen | LoRA fixed | LoRA shuffled |
| --- | ---: | ---: | ---: |
| **Both orders, primary** | **202** | **204** | **204** |
| Original | 202 | 204 | 204 |
| Swapped | 204 | 204 | 204 |
| Horizontal mirror | 201 | 204 | 204 |
| Subject and reference reversed | 103 | 204 | 204 |
| Paraphrase | 203 | 204 | 204 |
| All five conditions on the same photo | 100 | 204 | 204 |
| Both real placements, out of 103 pairs | 100 | 102 | 102 |

Every row except the last has denominator 206. No answer was invalid. Both adapters
gave identical letters on all 1,030 matched calls. [Counts](../results/transfer.csv)
and [paired effects](../results/transfer_paired.csv) are recomputed by CPU replay.

**Primary comparison.** Both adapters improved both-order accuracy by 0.97 percentage
points over frozen. The 95% paired interval spans 0.00 to 2.55 points. Only two
photos changed this endpoint and the baseline was already near the ceiling.
The large in-domain gain did not repeat on this test.

**Secondary comparison.** On role reversal the frozen model picked A in 206/206 calls.
The balanced labels make that 50.0% accuracy. Fixed and shuffled each reached 99.0%,
a difference of 49.03 points (95% interval 46.97 to 50.00). The intervention changes
which object is named first as well as its physical role. In this set the new subject
is always a chair, armchair or table. The result could depend on this asymmetry,
prompt form and object scale. A controlled follow-up would vary relative object size
while crossing subject order with option order.

Intervals resample 58 target-noun clusters, preserving all references, placements
and models within a draw. The 10,000 draws weight photos equally, not nouns.
Intervals are conditional on this dataset, model and greedy policy. Secondary
comparisons are unadjusted.

## Label audit

After scoring, visual inspection flagged two photos. In
[pillow_left_of_chair.jpeg](https://huggingface.co/datasets/amitakamath2/whatsup_vlms/blob/373b38706ec0f20a2506f61d6e7cae92aa89da31/controlled_images/pillow_left_of_chair.jpeg)
the pillow is to the viewer's right. In
[pillow_right_of_chair.jpeg](https://huggingface.co/datasets/amitakamath2/whatsup_vlms/blob/373b38706ec0f20a2506f61d6e7cae92aa89da31/controlled_images/pillow_right_of_chair.jpeg)
it is to the viewer's left. File names and gold captions agree with each other.
These were the only two photos both adapters missed in every condition. The tables
use the original labels throughout. This post-hoc observation has no independent
annotation review. The other two frozen both-order errors involve a glass and
tape to the right of an armchair.

## Efficiency

On a single M3 Pro with 18 GB unified memory, the mean model call took 320 ms
frozen, 361 ms fixed and 358 ms shuffled. Throughput was 3.12, 2.77 and 2.80 calls/s.
The [timing table](../results/efficiency.csv) separates model loading, prompt and
tensor preparation, generation, parsing and peak MLX allocation. Excluded costs
include file reads, image conversion, thumbnailing, process imports and one warm-up
per load. Models ran in fixed order, so the cost difference is descriptive.

## Repeat the probe

Train both variants as in the [live guide](live.md), then run `make transfer`.
The first call fetches about 47 MB of pinned photos, verifies SHA-256 hashes and
runs the five interventions for each model, one model at a time. Data stays under
`.local/whatsup` and new calls under `.local/transfer`. Run again after interruption
to continue. Use a fresh output directory if the configuration or code has changed.
`--adapters` can point to another directory with fixed and shuffled subdirectories.
`--historical` additionally checks the original adapter hashes. A newly trained adapter
normally has a different hash. The recorded path requires no weights or photo downloads.
