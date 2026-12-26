# Data preparation

Run these commands from the repository root after [installing W2M](../README.md#quick-start). Each tool downloads its selection files from [W2M-Data](https://huggingface.co/datasets/Gyj155/W2M-Data) on first use. Set `HF_HUB_OFFLINE=1` to reuse the cached files offline.

Each JSONL record contains a `uid`, a `task` and ordered `messages`. The roots JSON maps image and mask keys to local directories.

## RefCOCO

Set `COCO` to the [COCO 2014](https://cocodataset.org/#download) directory and `REFER` to the [annotation root](https://github.com/lichengunc/refer). Each dataset needs `instances.json` and either `refs(unc).p` (RefCOCO, RefCOCO+) or `refs(umd).p` (RefCOCOg).

```bash
python tools/prepare_refcoco.py --annotations "$REFER" --split val \
    --sample 1000 --output data/res-val.jsonl
```

This samples 1,000 expressions per dataset with seed 42. Omit `--sample 1000` for the full split. For [evaluation](evaluation.md), save the following as `data/res-roots.json` with your local path.

```json
{"coco2014": "/datasets/coco/train2014"}
```

## Training validation

Combine the 3,000 sampled expressions with one prompt for each of the 779 [ReasonSeg](https://github.com/dvlab-research/LISA) test images. The gallery uses 28 RefCOCOg and 32 ReasonSeg examples, including RefCOCOg cases outside the scored subset.

```bash
python tools/data/prepare_reasonseg.py --split-dir "$REASONSEG_TEST" --output data/reasonseg
python tools/prepare_refcoco.py --annotations "$REFER" --dataset refcocog --split val \
    --output data/refcocog-full-val.jsonl
python tools/prepare_validation.py --refcoco data/res-val.jsonl \
    --refcocog-full data/refcocog-full-val.jsonl --reasonseg data/reasonseg/test.jsonl \
    --output data/validation.jsonl
```

Add `coco2014` to a copy of `data/reasonseg/roots.json` and save it as `data/validation-roots.json`.

## GRES, multi-round and grounded captions

Place these datasets under `$RAW` using the directory names below.

| Dataset | Directory |
| --- | --- |
| [gRefCOCO](https://huggingface.co/datasets/FudanCVL/gRefCOCO) | `FudanCVL__gRefCOCO` |
| [GranD-f](https://huggingface.co/datasets/MBZUAI/GranD-f) | `MBZUAI__GranD-f` |
| [SegLLM](https://huggingface.co/datasets/Marlo-Z/SegLLM_dataset) | `Marlo-Z__SegLLM_dataset` |

```bash
python tools/data/prepare_core_data.py --raw "$RAW" --refer-root "$REFER" \
    --images "$COCO/train2014" --val-images "$COCO/val2014" \
    --include-openpsg --output data/grounded
```

For GCG evaluation, set `GCG_ANNOTATIONS` to the folder with the validation and test caption and mask JSONs. Set `GCG_IMAGES` to the human-annotated image directory.

```bash
python tools/data/prepare_gcg_eval.py --annotations "$GCG_ANNOTATIONS" \
    --coco2014 "$COCO" --ha-images "$GCG_IMAGES" --output data/gcg
```

Save the `asset_roots` object in `data/gcg/audit.json` as `data/gcg/roots.json`.

## VQA

Choose the matching TSV for SEED, MMStar, MMBench, MMMU, AI2D or MME. To use a custom JSON list of question IDs, pass `--ids "$IDS"`.

```bash
python tools/data/prepare_vqa.py --dataset seed --tsv "$SEED_TSV" --output data/seed
```

Pass `data/seed/records.jsonl` and a roots file containing `{}`. Image paths resolve relative to the manifest.

## General-purpose training

Run the [core converter](#gres-multi-round-and-grounded-captions) first.

- `REASONSEG_TRAIN` contains paired JPEG and JSON files. `ADE20K` points to the [ADE20K](https://ade20k.csail.mit.edu/) directory containing `objectInfo150.txt`.
- `FLICKR_TRAIN` and `GRANDF_TRAIN` point to the Flickr30k and human-annotated GranD-f training images.
- Set `LLAVA_CONFIG` to a local JSON file with the [LLaVA-1.5](https://github.com/haotian-liu/LLaVA) 665K annotations, the [Sa2VA-4B](https://huggingface.co/ByteDance/Sa2VA-4B) tokenizer and image roots. Keep the extracted `llava_data` prefix.

<details>
<summary>LLaVA configuration example</summary>

```json
{
  "annotation": "datasets/llava/llava_v1_5_mix665k.json",
  "weights": "models/tokenizer",
  "template": "phi3_chat",
  "max_length": 4096,
  "asset_roots": {
    "coco2014": "datasets/coco/train2014",
    "coco2014val": "datasets/coco/val2014",
    "llava_images": "datasets/llava/images"
  },
  "expected_source_counts": {
    "coco": 364100,
    "vg": 86417,
    "gqa": 72140,
    "ocr_vqa": 80000,
    "textvqa": 21953,
    "text_only": 40688
  }
}
```

</details>

```bash
python tools/data/prepare_groups.py --refer "$REFER" --coco-images "$COCO/train2014" \
    --reasonseg-train "$REASONSEG_TRAIN" --output data/groups
python tools/data/prepare_extra_gcg.py --annotations "$RAW/MBZUAI__GranD-f/train" \
    --flickr-images "$FLICKR_TRAIN" --ha-images "$GRANDF_TRAIN" --output data/extra
python tools/data/prepare_ade20k.py --dataset-root "$ADE20K" --output data/ade
python tools/data/prepare_llava665k.py --config "$LLAVA_CONFIG" --output data/llava

python tools/data/prepare_pool.py --groups data/groups/train.jsonl \
    --gcg data/grounded/gcg_train.jsonl --gres data/grounded/gres_train.jsonl \
    --multiround data/grounded/multiround_train.jsonl \
    --flickr data/extra/flickr30k_train.jsonl --grandf data/extra/grandf_ha_train.jsonl \
    --llava data/llava/train.jsonl --ade data/ade/train.jsonl --output data/pool.jsonl
python tools/prepare_stream.py --source data/pool.jsonl --task mixed --output data/train-768k.jsonl
```

To build `data/train-roots.json`, merge `data/groups/roots.json`, `data/ade/roots.json` and the `asset_roots` objects from `data/extra/audit.json` and `$LLAVA_CONFIG`. Use the same COCO paths for all converters.

## Specialist training

Each RES record groups up to three independent queries about one COCO image.

```bash
python tools/prepare_refcoco.py --annotations "$REFER" --split train \
    --output data/res-groups.jsonl
python tools/prepare_stream.py --task res --source data/res-groups.jsonl \
    --output data/res-specialist.jsonl
```

For `gres`, `gcg` or `multiround`, select the task from the 768K stream.

```bash
python tools/prepare_stream.py --task gres --source data/train-768k.jsonl \
    --output data/gres-specialist.jsonl
```

Each specialist stream contains 256,000 records. GRES samples 30% empty, 35% single-target and 35% multi-target queries. Multi-round sampling balances sources. GCG keeps their original proportions. The [training schedule](training.md#fine-tune-a-specialist) determines how many are used.
