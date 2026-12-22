# Sources and redistribution

The MIT license in the repository root applies to the original implementation.
Third-party data and model materials retain their own terms.

- **SpinBench** by Yuyou Zhang and coauthors. The [dataset card](https://huggingface.co/datasets/YuyouZhang/SpinBench)
  specifies Apache 2.0. [License text](licenses/Apache-2.0.txt). The evaluation subset comes
  from revision `291aaab6aa820f9975eff8a193914a240f5a60fe`. The 54 PNG files under
  `data/recorded/images/` are renamed original images. The portable mapping removes
  the image placeholder and preserves question text, adds local IDs, predicted boxes
  and crop coordinates, and separates answer labels. Illustrations, crops, overlays
  and the browser preview transform these images. Synthetic training data is built
  locally from the upstream archive.
- **Qwen3.5-2B** by the Qwen team. The [model card](https://huggingface.co/Qwen/Qwen3.5-2B)
  specifies Apache 2.0. No model tensors, tokenizer assets or adapters are distributed.
  Preserve the upstream license, notices and modification information when redistributing
  model derivatives. Check applicable rights separately before redistributing training data.
- **What'sUp** by Amita Kamath, Jack Hessel and Kai-Wei Chang. See the
  [authors' project](https://github.com/amitakamath/whatsup_vlms) and the
  [pinned dataset](https://huggingface.co/datasets/amitakamath2/whatsup_vlms/tree/373b38706ec0f20a2506f61d6e7cae92aa89da31).
  The project and dataset metadata specify MIT. This repository records source file
  identifiers, hashes, extracted noun pairs, binary labels and our measurements.
  No external photographs or four-caption question sets are bundled.
  See the [upstream notice](licenses/WhatsUp.txt).
- [MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm) is an optional MIT-licensed
  runtime dependency. Dependencies are installed separately and retain their licenses.

This independent implementation grew out of an individual project on visual cropping.
The inference controls, re-evaluation and additional transfer protocol are described
in the research notes. No assignment brief, lecture material, submission archive,
personal data, private repository history or raw model reasoning is distributed.
AI coding assistance was used for implementation, analysis and documentation.
