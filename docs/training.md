# Training

[Prepare the data](data.md) and download the backbone listed in the W2M recipe. Set `BACKBONE` to that local directory. `--config` accepts a W2M Hub ID or a local directory containing `training_config.json` and `rank_costs.npz`.

## Train a general-purpose model

```bash
torchrun --standalone --nproc-per-node=8 --module w2m.train \
    --config Gyj155/W2M-2B --backbone "$BACKBONE" \
    --records data/train-768k.jsonl --roots data/train-roots.json --output runs/base \
    --validation-records data/validation.jsonl --validation-roots data/validation-roots.json
```

| Setting | Default |
| --- | --- |
| Schedule | 768,000 records over 12,000 updates |
| Global batch | 64 records (8 GPUs × 8 accumulation steps × 1 record) |
| InternVL3 LoRA (vision and language) | `lora_rank=256`, `lora_alpha=512`, `lora_dropout=0.05` |
| Trainable components | Vision and language LoRA adapters, visual connector, vocabulary parameters and spatial decoder |
| Validation | Per-dataset scores and a 60-example gallery every 1,000 steps and at the final update |

The 12,000-step W2M-2B and W2M-8B runs used these LoRA defaults. The training recipe can override each setting independently. When reusing adapters, match the rank and alpha of the original run.

Omit both validation flags to skip evaluation. Qwen3.5-9B uses ZeRO-1 optimizer sharding.

### Checkpoint and resume

For a one-step smoke test, append `--stop-after-step 1`. To continue, replace that flag with `--resume runs/base/step000001.pt` and keep the other arguments. This restores the trainable weights, optimizer and per-rank RNG states.

## Fine-tune a specialist

Set `MODEL` to the local W2M-8B directory for this RES example.

```bash
torchrun --standalone --nproc-per-node=8 --module w2m.train \
    --config Gyj155/W2M-8B-RES --finetune-from "$MODEL" \
    --records data/res-specialist.jsonl --roots data/res-roots.json \
    --output runs/res --stop-after-step 1000
```

`--finetune-from` adds fresh adapters to the fused parent and reuses its decoder and phrase embeddings. To reuse trained adapters with a fresh optimizer, replace `--finetune-from "$MODEL"` with `--backbone "$BACKBONE" --initial-checkpoint "$PARENT_CHECKPOINT"`. Use the matching backbone and training checkpoint for the specialist's size.

Set `--stop-after-step` to the selected update below. The cosine schedule spans 4,000 updates with 50 warmup steps.

| Parent | RES | GRES | GCG | Multi-round |
| --- | ---: | ---: | ---: | ---: |
| 2B | 2,800 | 1,800 | 2,800 | 800 |
| 8B | 1,000 | 1,800 | 2,600 | 800 |

## Export for inference

```bash
python -m w2m.export --backbone "$BACKBONE" \
    --checkpoint runs/base/step012000.pt --output models/W2M-2B
```

For runs started with `--finetune-from`, pass the same parent directory to `--backbone` during export.
