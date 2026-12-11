# AstraCoreNova demo guide

[Open the live workspace](https://astracore-nova.vercel.app/web/workspace/)

## Show the current release

1. Wait for **Astra Mini · INT8** to load. Ask **How do I pin a chat?** and send. This is a predefined guided answer, not generated model output.
2. Refresh the page and reopen the conversation. History persists only in this browser. In **Settings → History and data**, export the current chat.
3. Switch to **Astra Mini · Original**, or choose **Settings → Model and response → Experimental model text** to try character generation. The two checkpoints use the same small original model. Experimental text can be incoherent and does not use previous chat turns.

## Reproduce locally

Run `python -m http.server 8000` from the repository root and open `http://localhost:8000/web/workspace/`. Python 3.10 or later is required to run the training and evaluation scripts. Run `python nova_quantize.py` to compare checkpoints and `python -m unittest -v test_nova test_quantize` for model tests.

| Checkpoint | File bytes | Held-out character perplexity |
|---|---:|---:|
| Original | 39,080 | 16.0051 |
| INT8 | 6,905 | 16.0189 |

The same 458 authored held-out character targets were evaluated. INT8 reduces on-disk size; these measurements do not establish faster inference or conversational accuracy.

## What was verified

The signed-out deployment's workspace HTML, CSS, JavaScript, logo and two model files matched the GitHub blobs. Browser tests on those exact files at 390 and 1280 px verified guided help, both checkpoint loads, history after refresh, full-screen Settings and chat export. This is a guest-mode prototype. Live sign-in, account sync, attachment reading and an Android device-verified build are not part of this demo.
