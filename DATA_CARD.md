# Data card

## SpinBench · historical evaluation

Source: [SpinBench](https://huggingface.co/datasets/YuyouZhang/SpinBench/tree/291aaab6aa820f9975eff8a193914a240f5a60fe)
by Zhang et al., [paper](https://arxiv.org/abs/2509.25390). This study uses
`infinigen_spatial_relation_grounding_left_right`, a synthetic, viewer-relative task.
The subset includes 60 direction questions and 40 questions that ask which of two
objects is on a named side. Splitting by connected image and base-question identifiers
kept the 20 development items separate from the 100 evaluation items.

- [mapping.json](data/recorded/mapping.json) maps each question to its source ID, one
  of 54 renamed images, prompt, predicted pixel boxes and crop windows. Coordinates use
  a top-left origin. The prompt excludes the upstream image placeholder.
- [labels.json](data/recorded/labels.json) contains original-order answers. Inference
  uses inputs only. The scorer can map a swapped prediction back to its initial meaning.
- [predictions.csv](data/recorded/predictions.csv) has one row per run, question, view,
  order and base seed. Fourteen truncated answers have no final letter. Retain these
  rows in all denominators. Raw reasoning, system logs and local paths are excluded.
- [provenance.json](data/recorded/provenance.json) records source hashes and configuration.
  A [manifest](data/recorded/sha256.json) protects the exported files against accidental edits.

## Synthetic supervision · locally generated

Read the far/near and front/behind categories from the same pinned test archive.
Exclude identical images and shared named object centres or layouts against the entire
left/right category. Derive left/right from horizontal centres, retain a minimum gap
of 53 pixels and check order with a frozen localizer. The threshold used geometry
from the held-out category. A tie in the predicted centres passed the original strict
comparison as “not left.” Localizer screening favors easier pairs.

Split the retained 26 pairs before mirroring. There are 22 training pairs and four
validation pairs. Four question forms × two orientations × three image formats yield
24 rows per pair, or 528 and 96 rows per variant. The [training archive](data/recorded/training.json)
stores aggregate diagnostics, adapter hashes and loss samples. Build images locally
using the [training guide](docs/live.md). These examples do not count as 624 independent
scenes. Different views of a shared underlying room cannot be ruled out. No claim is
made about overlap with model pretraining.

## What'sUp · independent photo probe

Source: [Kamath, Hessel and Chang](https://github.com/amitakamath/whatsup_vlms),
[dataset revision](https://huggingface.co/datasets/amitakamath2/whatsup_vlms/tree/373b38706ec0f20a2506f61d6e7cae92aa89da31).
The pinned distribution shuffles four caption candidates and records the correct
one in `gold_index`. Select every horizontal gold caption and convert it to a
binary viewer-relative question, as fixed in the [protocol](docs/protocol.md).
The 206 photographs span 103 object pairs, 58 target nouns and only three reference
nouns. Each pair has two distinct photographs, one per placement. A mirrored image
is a separate intervention on a given photograph.

The [cohort](data/transfer/cohort.jsonl) is ordered by filename. The zero-based
`photo` index in [responses](data/transfer/responses.jsonl) joins to this order.
Only RGB pixels and prompted names enter the model. The loader checks the
[photo hashes](configs/evaluation/photos.json). No external photographs are distributed.
Two images appear to have their directions interchanged. Scores retain the original
labels. See the [post-hoc inspection](docs/transfer.md#label-audit).

See [notices and redistribution terms](NOTICE.md) for the distinct data and code licenses.
