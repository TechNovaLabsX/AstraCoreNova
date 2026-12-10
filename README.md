# AstraCoreNova

[Open the model lab](https://astracore-nova.vercel.app/web/)

A TechNova Labs experiment in building a small language model from scratch, with a browser interface for viewing generated text. This release is an **original 1,927-parameter character model**, not a large language model or a reliable general assistant. It does not use any external checkpoint, model provider, or proprietary training corpus.

## Run

Install Python 3.10 or later. The trainer uses the standard library.

    python nova_train.py --steps 9000
    python -m unittest -v test_nova
    python -m http.server 8000

Open `http://localhost:8000/web/`, fill the sample prompt, and generate. The browser downloads the bundled checkpoint from the same site; no prompts leave the browser. Each prompt runs independently, with no other conversation context. Browser repeats with the same prompt and seed are deterministic. The separate Python and JavaScript generators are not required to produce the same random stream.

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

![Desktop model lab with the actual generated output](docs/model-lab-1280.jpg)

[Mobile model-lab screenshot](docs/model-lab-390.jpg)

## Status

This is a tested first experiment, not the requested full LLM or a final project report. A larger original checkpoint requires a suitable licensed corpus, repeatable evaluations and appropriately scoped training compute.
