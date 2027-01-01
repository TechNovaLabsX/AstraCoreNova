# AstraCoreNova Mini

AstraCoreNova Mini is an English-only, decoder-only Transformer language model trained locally from random initialization. It is an original learning-scale implementation; it is not a pretrained or hosted model.

## Hardware and audit

- Repository started empty in this workspace.
- Tested host: Apple M5, 10 CPU cores, 16 GB unified memory, 360 GB free disk.
- Python: 3.9.6 initially available.
- Supported runtime: PyTorch, NumPy, Flask, and pytest.
- No existing AstraCoreNova assets or branding were present to preserve.

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 scripts/train_tokenizer.py --input data/raw --output artifacts/tokenizer
python3 scripts/prepare_dataset.py --input data/raw --output artifacts/data
python3 scripts/train.py --resume
python3 scripts/evaluate.py
python3 scripts/serve.py
```

Open `http://127.0.0.1:5000`.

## Model

- 4096-token original byte-pair vocabulary
- 4 Transformer blocks
- 128 model dimensions
- 4 attention heads
- 512 feed-forward dimensions
- 512-token maximum context
- Causal attention and rotary position embeddings
- Tied token embedding and output projection
- Random initialization

The model has more than 1,000,000 trainable parameters. Exact counts are printed by the model and training scripts.

## Training data

Place lawful English text files, with one `.txt`, `.md`, or `.jsonl` file per source, in `data/raw/`. The scripts do not fetch training data. Include license and provenance notes in `data/raw/PROVENANCE.md`. A small original seed corpus is included for a smoke run only; it is not enough to produce broad knowledge or high-quality prose.

## Limitations

This is a 1M–1.3M parameter learning model. It can exhibit repetition, factual errors, poor reasoning, and limited vocabulary. It is not production-quality and must not be presented as ChatGPT-level or as an external pretrained model.

## Actual smoke-run results

- Exact trainable parameter count: 1,311,872
- Device used: Apple MPS
- Training steps: 30
- Initial training loss: 8.3162
- Final measured training loss: 2.2398
- Initial validation loss: 8.0077
- Final validation loss: 16.0520
- Held-out test perplexity: 2195.8889
- Generation benchmark: 24 tokens in 5.4811 seconds, 4.379 tokens per second
- Genuine checkpoint: `artifacts/checkpoints/astracorenova-mini.pt`
- Training is not complete on a broad corpus. Validation worsened on the project seed corpus, so the model must not be described as generally knowledgeable.

## Smart Mini status

- Exact trainable parameter count: 13,767,552
- Vocabulary: 8192 tokens
- Architecture: 6 Transformer blocks, 384 dimensions, 6 heads, SwiGLU width 1024
- Maximum context: 512 tokens
- Apple MPS benchmark: 0.024589 seconds for one 64-token forward/backward/AdamW step
- FP32 checkpoint estimate: 0.055 GB
- No Smart Mini checkpoint exists yet; the UI and API report it as untrained
- A genuine corpus and 8192-token tokenizer are still required before training

## Remaining work

No substantial external corpus was present in the workspace, so it has not been fabricated. Supply multiple distinct lawful English documents to `data/raw/` before pretraining. The dataset script requires independent, non-empty training, validation, and test splits. The seed corpus remains only for implementation verification.
