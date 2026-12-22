# Transfer protocol · locked before inference

Does an adapter trained on synthetic scenes retain **both-order accuracy** on photographs?
Compare the archived fixed and shuffled checkpoints against the frozen base. No retraining,
prompt search, sample removal or selection on these results. This local protocol lock precedes
generation. It is not an independently registered study.

## Population

Use every left/right gold caption in the [pinned test file](https://huggingface.co/datasets/amitakamath2/whatsup_vlms/blob/373b38706ec0f20a2506f61d6e7cae92aa89da31/test.json)
of What'sUp Controlled Images A. Select by `gold_index` in this distribution and check direction
against the file name. There are 103 ordered object pairs, each photographed once per side,
206 images in all. Extract names in caption order. Keep every pair, including unusual objects.
Never pass a path, caption, direction label or file metadata to the model. Images stay local.

The [original benchmark](https://github.com/amitakamath/whatsup_vlms) scores image–caption
matching among four candidates. Here we ask a binary viewer-relative question to isolate
option sensitivity. This score cannot be placed on the original leaderboard.

## Intervention and endpoints

One unaugmented photo per call, RGB, aspect preserved, longest side at most 384 px
(Lanczos). Mirror after resizing for the reflection intervention. Use the same letter-only
system message and direct prompt as SpinBench, thinking off, greedy decoding,
eight-token limit. Reset seed to 4542. The first prompt is
"From the viewer's perspective, is {target} on the left or right of {reference} in the image?"
with A = left, B = right. Present five variations per photo, in the order below.

| Intervention | Image | Prompt change | Expected letter vs original |
| --- | --- | --- | --- |
| Original | As given | None | Same |
| Swap | As given | A = right, B = left | Opposite |
| Mirror | Horizontal reflection | None | Opposite |
| Reverse | As given | Exchange target and reference | Opposite |
| Paraphrase | As given | Use the question in the [configuration](../configs/evaluation/transfer.yaml) | Same |

Primary endpoint is the fraction of images answered correctly in both original and swapped
order. Report paired differences in percentage points against frozen. Secondary endpoints
are single-condition accuracy, invalid rate, letter preference, consistency relative to
the original after transforming the letter, and success on both real placements of a pair.
Invalid answers fail every comparison that involves them. Report descriptive 95% percentile
intervals over 10,000 paired bootstrap draws of **target noun** clusters (58), carrying
the photos for all references, directions, interventions and models together. Weight
photos equally within each draw. Three reference objects recur and backgrounds repeat.
These intervals do not measure transfer to new backgrounds or training seeds.

Run frozen, fixed and shuffled sequentially on one device. Exclude a warm-up on a blank
image per load. Measure model loading separately. Record prompt and image processing,
generation, parsing, and peak MLX allocation per call. Model-call throughput excludes
disk I/O, RGB conversion and resizing. Device state and fixed run order can affect timing.
