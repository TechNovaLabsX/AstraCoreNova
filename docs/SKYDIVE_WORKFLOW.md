# AstraCoreNova — local development workflow for SkyDive
Project owner: TechNova Labs. Use this public repository as the source of truth and preserve existing work. The current release is a browser-based guest chat workspace and independent original tiny-model research project, not a general assistant or a complete native Android app.

## Brand and interface
Use the existing approved original assets unchanged:
- `web/workspace/astracorenova-logo.png` — full existing logo.
- `web/workspace/astra-mark.svg` — app icon mark (blue star/cyan orbit).
Reuse the mark for app surfaces, favicon and launcher icon; generate necessary raster sizes from the existing vector if a native Android app is implemented. No new logo, no OpenAI/ChatGPT logo, name or proprietary artwork. Aim for familiar clean chat-product layout: conversation drawer, new chat and history, centered composer, attachments, model selection, readable messages, streaming/cancel affordances, settings, mobile-responsive safe areas. Use original AstraCoreNova branding and code. Never represent unsupported functionality as working.

## Development setup on Mac
1. Open existing repo in VS Code; pull current branch cleanly, preserving local changes. Inspect README and all existing source before changing anything. Keep local and public repo data free from secrets.
2. Python 3.10+; run `python3 -m http.server 8000` from root and open http://localhost:8000/web/workspace/. Inspect browser behavior and current model checkpoint loading. Current source `web/workspace/index.html`, `workspace.js`, and `workspace.css`; preserve working functions. Studio is a separate local flowchart renderer, not AI generated image/video.
3. Run `python3 -m unittest -v test_nova test_quantize`. Existing `qa/guided_regression.py` uses Playwright; install its test dependency in a local venv if needed; inspect its CLI and run it, including 390px mobile and 1280px desktop. Use actual checks, not optimistic placeholders.
4. Preserve local chat history, search, pin, settings, export, guided responses and experimental generation; fix broken interactions before adding features. Keep Guest mode unless genuine account functionality is implemented and explicitly requested. Attachment selection alone is not content understanding.

## Own model research — absolutely no external AI
- Current Astra Mini original 1,927-parameter character language model lives in `nova_train.py` and committed checkpoints under `models/`. It is experimental and not capable of full conversational accuracy. Guided help remains separate and clearly labeled.
- Train locally using the repository's owned/authorized datasets and code: `python3 nova_train.py --steps 9000`, `python3 nova_quantize.py`, then unit tests. Measure the existing held-out data before/after; never train on holdout. Record parameter counts, file sizes, loss/perplexity, evaluation coverage and limitations. Avoid modifying the committed baseline unless actual evaluation supports it.
- Develop larger original Tamil/English model as a distinct versioned experiment (approximately one million parameters is a research target, not a claim of present capability). Implement a tokenizer, model architecture, training/evaluation, checkpoint, local inference and quantization using own code and legitimately licensed or self-authored data. No OpenAI, Gemini, Claude, Grok, other external AI API, hosted inference, third-party pretrained model weights or hidden remote fallback. General-purpose open-source mathematical/framework libraries are permissible for computation, but do not substitute another model. No fake generated answers or pretending a predefined response came from the model.
- Test prompt behavior, reproducibility, out-of-distribution handling, Tamil/English quality, bounded output, private local inference and offline operation. Disclose actual benchmark results and documented failure cases.
- Do not enable external network calls without approval. Inspect client requests and reject third-party model endpoint dependencies; account/sync or genuine file parsing require separately implemented features and tests.

## Android
Only if an Android project already exists, inspect and continue it. Otherwise propose/implement a real local Android project using the existing original local engine and UI, not a website masquerading as a completed native app. Use original launcher icon, package ID chosen consistently with existing code, supported Android SDK, ARM64 when native libraries require it; local build and test. Verify install, cold launch, chat/history/settings/model, no external AI inference, no crash, and device performance. Do not publish, deploy, spend money, or claim an APK without verified output. Share exact path and logs.
