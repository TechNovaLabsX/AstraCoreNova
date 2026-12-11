# AstraCoreNova

<img src="web/workspace/astracorenova-logo.png" alt="AstraCoreNova by TechNova Labs" width="220">

[Version downloads on GitHub Releases](https://github.com/TechNovaLabsX/AstraCoreNova/releases)

[![Original INT8 checkpoint](https://github.com/TechNovaLabsX/AstraCoreNova/actions/workflows/int8.yml/badge.svg)](https://github.com/TechNovaLabsX/AstraCoreNova/actions/workflows/int8.yml)

[Open AstraCoreNova Chat Workspace](https://astracore-nova.vercel.app/web/workspace/)

A TechNova Labs experiment in building a small language model from scratch, with a browser interface for viewing generated text. This release is an **original 1,927-parameter character model**, not a large language model or a reliable general assistant. It does not use any external checkpoint, model provider, or proprietary training corpus.

## Run

Install Python 3.10 or later. The trainer uses the standard library.

    python nova_train.py --steps 9000
    python -m unittest -v test_nova
    python -m http.server 8000

Open `http://localhost:8000/web/workspace/`, enter a prompt, and generate. The browser downloads the bundled checkpoint from the same site; no prompts leave the browser. Each prompt runs independently, with no other conversation context. Browser repeats with the same prompt and seed are deterministic. The separate Python and JavaScript generators are not required to produce the same random stream.

For the browser checks, install Playwright and Chromium, then run `python test_web.py`.

## Architecture

The trainer maps individual characters to learned embeddings and combines the last 16 with fixed position weights. A nonlinear projection followed by a learned softmax predicts the next character. The network is trained by cross-entropy and stochastic gradient updates. Special markers represent sequence boundaries and unknown characters. The JavaScript inference uses the same trained weights locally.

The 16 training examples and four held-out examples were written for this experiment and are included in `data/`. They contain fictional, non-private educational questions. The split consists of separate authored exchanges, not a benchmark of real assistant usage. Some concepts and common phrases overlap across the split.

## Measured output

| Character-level holdout metric | Random initialization | After 9,000 updates |
| --- | ---: | ---: |
| Perplexity | 46.9151 | 16.0051 |
| Top-one accuracy | 4.59% | 25.11% |

The holdout contains 458 character targets. See [the saved metrics](models/metrics.json) and [trainer code](nova_train.py). This narrow result is evidence of learning on a small task, not response quality, factual accuracy, reasoning, or capability in additional languages. The generated output can be incoherent.

## Status

This is a tested first experiment, not the requested full LLM or a final project report. A larger original checkpoint requires a suitable licensed corpus, repeatable evaluations and appropriately scoped training compute.

## INT8 checkpoint experiment

The [packed INT8 checkpoint](models/astracore-nova-char-int8.json) uses symmetric signed bytes and a separate scale for each embedding/output row, plus one scale for the bias. It is derived only from the original trained checkpoint; no retraining or external model was used.

| Measure | Original checkpoint | INT8 storage |
|---|---:|---:|
| JSON file bytes, including metadata | 39,080 | 6,905 |
| Held-out character perplexity, lower is better | 16.0051 | 16.0189 |
| Top-one held-out character accuracy | 25.11% | 25.33% |

These are measurements on the same 458 synthetic held-out targets. The small accuracy difference is not evidence of better conversation quality. The chat workspace can switch between the original and INT8 checkpoints. INT8 reduces storage; the Python benchmark decodes to floats, so this is not a claim of faster inference or lower runtime memory.

Run the reproducible comparison with `python nova_quantize.py` and the codec checks with `python -m unittest -v test_quantize`. The benchmark reports the median of five passes after a warm-up; it excludes checkpoint reading and decoding. To regenerate the packed file, use `python nova_quantize.py --write`.

## Chat workspace

From the checkout, run `python -m http.server 8000` and open `http://localhost:8000/web/workspace/`. This workspace has local chat history, search, named folders, and a switch between the original and INT8 variants. Both are the same tiny original character model; the conversation history is shown for review and is not fed into subsequent prompts.

The attachment picker offers Camera, Photos, and Files. Camera behavior depends on browser/device support. File content is not read, uploaded, stored, or passed to the text model. Up to three attachment names can be visible in a chat. Chats and folder names are stored only in the current browser. Delete a chat before sharing that browser with others.

The existing model lab route remains available. The workspace is an experimental view, not a claim of ChatGPT feature or model parity.
