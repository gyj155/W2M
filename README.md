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

## Quick start

The tested environment uses Python 3.11, PyTorch 2.7.1 and CUDA 12.8. Choose the dependency set for your checkpoint. The InternVL3 main models, their specialists and the Sa2VA-initialized model use the following installation.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install '.[internvl3]'
```

For InternVL3.5 and Qwen3-VL, install `.[native]` in a separate environment. For Qwen3.5, install `.[native,qwen35]`. See [training](docs/training.md) for the hardware and optimizer settings.

Point `MODEL` to a downloaded W2M model directory. The inference loader also accepts a Hugging Face model ID. For an image containing a bicycle, run

```bash
python -m w2m.predict --model "$MODEL" --image street.jpg \
    --question "Please segment the bicycle in this image." --output bicycle.png
```

The output is a binary PNG at the input resolution. White pixels indicate the requested object. Each Hugging Face model repository includes the backbone, spatial decoder, processor and training recipe.

## Models

| Model | Hugging Face |
| --- | --- |
| InternVL3 | [2B](https://huggingface.co/Gyj155/W2M-2B) · [8B](https://huggingface.co/Gyj155/W2M-8B) |
| InternVL3.5 | [2B](https://huggingface.co/Gyj155/W2M-InternVL3.5-2B) · [8B](https://huggingface.co/Gyj155/W2M-InternVL3.5-8B) |
| Qwen3-VL | [2B](https://huggingface.co/Gyj155/W2M-Qwen3-VL-2B) · [8B](https://huggingface.co/Gyj155/W2M-Qwen3-VL-8B) |
| Qwen3.5 | [2B](https://huggingface.co/Gyj155/W2M-Qwen3.5-2B) · [9B](https://huggingface.co/Gyj155/W2M-Qwen3.5-9B) |
| Sa2VA-InternVL3 | [8B](https://huggingface.co/Gyj155/W2M-Sa2VA-InternVL3-8B) |
| InternVL3 · RES | [2B](https://huggingface.co/Gyj155/W2M-2B-RES) · [8B](https://huggingface.co/Gyj155/W2M-8B-RES) |
| InternVL3 · GRES | [2B](https://huggingface.co/Gyj155/W2M-2B-GRES) · [8B](https://huggingface.co/Gyj155/W2M-8B-GRES) |
| InternVL3 · GCG | [2B](https://huggingface.co/Gyj155/W2M-2B-GCG) · [8B](https://huggingface.co/Gyj155/W2M-8B-GCG) |
| InternVL3 · Multi-round | [2B](https://huggingface.co/Gyj155/W2M-2B-MR) · [8B](https://huggingface.co/Gyj155/W2M-8B-MR) |

## Training and evaluation

To help reproduce our results, we release [training curves](https://huggingface.co/datasets/Gyj155/W2M-Training-Curves) for all 17 W2M models across 25 training runs.

W2M-2B and W2M-8B use LoRA with rank 256, alpha 512 and dropout 0.05 on both the vision encoder and the language model.

- [Data preparation](docs/data.md) uses the [W2M-Data manifests](https://huggingface.co/datasets/Gyj155/W2M-Data) to build training and evaluation records.
- [Training](docs/training.md) covers the data format, model configurations, distributed training, fine-tuning and resumption.
- [Evaluation](docs/evaluation.md) describes the supported tasks, split definitions, scoring and output files.
- [Third-party components](docs/third_party.md) lists the upstream sources and their notices.

## Repository layout

```text
src/w2m/
├── modeling/      # Backbones, spatial decoder, vocabulary and losses
├── data/          # Records, conversation batches, phrase spans and masks
├── training/      # Optimization, batch scheduling, fine-tuning and checkpoints
├── inference/     # Direct segmentation and multi-turn conversations
├── benchmarks/    # Task evaluators, metrics and qualitative results
└── vendor/        # Third-party implementations and licenses
```

## Citation

```bibtex
@article{guo2026w2m,
  title   = {Words to Masks: Pixel Grounding by Reading Out Pretrained MLLM Representations},
  author  = {Guo, Yejie and Yuan, Haobo and Wang, Haotao and Tsai, Chung-Chi and Lee, Hsin-Ying and Yang, Ming-Hsuan},
  journal = {arXiv preprint arXiv:2612.02971},
  year    = {2026}
}
```

## License

W2M is released under the [Apache License 2.0](LICENSE).
