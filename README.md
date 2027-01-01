<p align="center">
  <img src="web/workspace/astracorenova-logo.png" alt="AstraCoreNova by TechNova Labs" width="340">
</p>

<h1 align="center">AstraCoreNova</h1>
<p align="center">
  <a href="https://astracore-nova.vercel.app/web/workspace/">Open web demo</a> ·
  <a href="https://astracore-nova.vercel.app/web/about/">Project overview</a> ·
  <a href="https://github.com/TechNovaLabsX/AstraCoreNova/releases">GitHub Releases</a> ·
  <a href="docs/DEMO-GUIDE.md">Demo guide</a>
</p>

AstraCoreNova is a browser-based chat workspace and an independent small-model research project from TechNova Labs. The public demo runs in guest mode: it gives guided answers to common app questions, keeps conversations in your browser, and offers a separate experimental text generator. It does not need an external AI API.

## Try the workspace

1. Open the web demo and ask **How do I pin a chat?** or **என் chat-ஐ எப்படி சேமிப்பது?**. Guided answers in Tamil and English cover workspace actions; they are not general model answers
2. Open the sidebar to start a chat, search history, or pin a conversation.
3. Open **Settings** to adjust the app or export the current chat. History is local to this browser; the demo is not cloud synced.

| Chat workspace | Mobile settings |
| :--- | :--- |
| ![AstraCoreNova guest chat workspace](docs/screenshots/workspace-current-desktop.jpg) | ![AstraCoreNova full-screen settings on mobile](docs/screenshots/workspace-current-settings.jpg) |

## Flowchart Studio

[Open Flowchart Studio](https://astracore-nova.vercel.app/web/studio/) to turn two to eight Tamil or English step labels into a diagram. Export a PNG image or, where supported, a short animated diagram video. The browser draws the labels you enter; this is not a generative media model. No input is uploaded.

## Models and account access

- **Live demo:** Astra Mini is the original **1,927-parameter** experimental character model. Guided replies and generated replies are separate modes. It is not a general-purpose assistant.
- **In development:** A separate, approximately **1 million parameter** Tamil/English text model is being trained and evaluated. It is not used by the live demo.
- **Not in this release:** Hosted login, cross-device chat sync, attachment understanding, and generative image or video output. Attachment pickers keep only the file name in chat history.

## Downloads by version

Use the repository's **Releases** section and open **Assets** for the version you want. A GitHub-generated source archive is not an Android APK. Check each version's release notes for supported features and device testing.

## Run the current demo locally

From the repository root, use Python 3.10 or later:

```sh
python -m http.server 8000
```

Open `http://localhost:8000/web/workspace/`. To reproduce the original model, run `python nova_train.py --steps 9000`, then `python -m unittest -v test_nova test_quantize`.


## Native Android development handoff (not a finished APK)
Read [SkyDive workflow](docs/SKYDIVE_WORKFLOW.md), [native UI design spec](design/ANDROID_UI_SPEC.md), [design board](design/AstraCoreNova-native-UI-board.png), [design tokens](design/tokens.json), [launcher resources](android-branding/README.md), and [copy-paste SkyDive prompt](docs/SKYDIVE_PROMPT.txt). The native app and larger original model still require implementation and verified testing; existing guest web demo remains unchanged.
