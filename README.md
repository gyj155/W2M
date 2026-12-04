<div align="center">

# Words to Masks: Pixel Grounding by Reading Out Pretrained MLLM Representations

[![arXiv](https://img.shields.io/badge/arXiv-2612.02971-b31b1b.svg)](https://arxiv.org/abs/2612.02971)
[![Project Page](https://img.shields.io/badge/Project-Page-0072B2.svg)](https://gyj155.github.io/W2M/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-ffc107.svg)](https://huggingface.co/collections/Gyj155/w2m)

</div>

**W2M** gives multimodal LLMs pixel-level grounding without an external segmenter, `[SEG]` tokens, or changes to the LLM. Each image patch reads the contextualized text states it needs, and a lightweight decoder turns them into a mask. A frozen MLLM already reaches 70% cIoU; with adaptation, W2M matches SAM-based methods with 83% fewer added parameters, 87% lower latency, and only a 1.3% average VQA drop.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="W2M overview: image patches read words differently to produce mask logits; a frozen MLLM reaches 70% cIoU and an adapted one 80%; fewer added parameters, lower latency and a small VQA drop compared with a SAM-based baseline.">
</p>

<p align="center">
  <img src="assets/method.png" width="100%" alt="W2M architecture: native vision features from the MLLM backbone, adaptive text readout where image patches attend to contextualized text states, and a lightweight four-block decoder.">
</p>

## TODO

- [x] Release paper ([arXiv](https://arxiv.org/abs/2612.02971))
- [x] Release weights ([Hugging Face](https://huggingface.co/collections/Gyj155/w2m))
- [ ] Release inference code
- [ ] Release training code

## Citation

```bibtex
@article{guo2026w2m,
  title   = {Words to Masks: Pixel Grounding by Reading Out Pretrained MLLM Representations},
  author  = {Guo, Yejie and Yuan, Haobo and Wang, Haotao and Tsai, Chung-Chi and Lee, Hsin-Ying and Yang, Ming-Hsuan},
  journal = {arXiv preprint arXiv:2612.02971},
  year    = {2026}
}
```
