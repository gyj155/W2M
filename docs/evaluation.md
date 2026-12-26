# Evaluation

Set `MODEL` to a W2M Hub ID or exported model directory. [Prepare the records and roots](data.md), then use a fresh output directory per run. For one GPU, set `--nproc-per-node=1`.

## RefCOCO and ReasonSeg

```bash
torchrun --standalone --nproc-per-node=8 --module w2m.evaluate \
    --model "$MODEL" --records data/res-val.jsonl --roots data/res-roots.json \
    --output results/res
```

The example evaluates 1,000 expressions per RefCOCO dataset. For full splits, prepare the manifest without `--sample`. For ReasonSeg, use `data/reasonseg/test.jsonl` and `data/reasonseg/roots.json`.

`summary.json` reports cIoU (pooled pixels), gIoU (mean per expression) and Boundary IoU by dataset at the original mask resolution. Scoring ignores label 255 and skips fully ignored masks. Two empty masks score 1 for individual IoU.

## Generated answers

```bash
torchrun --standalone --nproc-per-node=8 --module w2m.benchmarks.generation \
    --task gres --model "$MODEL" --records data/grounded/gres_official_val.jsonl \
    --roots "$ROOTS" --output results/gres
```

For GRES and multi-round evaluation, map `coco2014` and `coco2014val` to the COCO train2014 and val2014 image directories in `$ROOTS`.

| Task | Input | Max new tokens |
| --- | --- | ---: |
| `gres` | One expression and its union mask | 192 |
| `mr` | One conversation using prior predictions | 192 |
| `gcg` | One image and caption prompt | 512 |
| `vqa` | Multiple choice, yes/no or open answer | 32 / 8 / 64 |

Multi-round scores include failed and subsequent turns. GRES uses the generated answer to detect absent targets.

New training uses `<p>…</p>`. Evaluation also accepts legacy 8B markers (`<p_s>…<p_e>`) and maps prompts to the checkpoint vocabulary.

## Grounded caption scoring

```bash
torchrun --standalone --nproc-per-node=8 --module w2m.benchmarks.generation \
    --task gcg --model "$MODEL" --records data/gcg/val.jsonl \
    --roots data/gcg/roots.json --output results/gcg

python -m pip install '.[gcg]'
python tools/prepare_gcg_scorer.py --destination "$SCORER_ASSETS"
python -m w2m.benchmarks.score_gcg --annotations "$GCG_ANNOTATIONS" \
    --predictions results/gcg/predictions --assets "$SCORER_ASSETS" \
    --split val --output results/gcg/metrics.json
```
