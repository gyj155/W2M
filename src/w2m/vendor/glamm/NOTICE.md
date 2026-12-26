Upstream: MBZUAI GLaMM, https://github.com/mbzuai-oryx/groundingLMM

`evaluate_original.py` comes from `eval/gcg/evaluate.py`.
The upstream Apache 2.0 license is included here.

`w2m.benchmarks.score_gcg` uses the upstream greedy mIoU and
phrase-mask recall functions unchanged. It resolves the BERT model to a pinned
local snapshot, supplies the original NumPy IoU utility, and caches repeated
text embeddings. It runs the original AP50 convention (all confidence scores
1.0), PTB tokenization, METEOR and CIDEr. SPICE, BLEU and ROUGE are not run.
