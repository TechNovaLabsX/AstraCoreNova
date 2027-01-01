import argparse
import json
import sys
import threading
import time
import html
import re
import urllib.parse
import urllib.request
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from astracorenova.inference import AstraCoreNovaInference
from astracorenova.tokenizer import EnglishBPETokenizer


app = Flask(__name__, static_folder="../web", static_url_path="")
inference = None
inference_lock = threading.Lock()
checkpoint_path = Path("artifacts/checkpoints/astracorenova-mini.pt")
tokenizer_directory = Path("artifacts/tokenizer")


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/output")
@app.route("/output.html")
def output_report():
    return send_from_directory(app.static_folder, "output.html")


@app.route("/api/health")
def health():
    return jsonify({"ok": True, "offline": True, "service": "AstraCoreNova Mini"})


@app.route("/api/status")
def status():
    if not checkpoint_path.exists():
        return jsonify({
            "status": "not_trained",
            "message": "No genuine AstraCoreNova checkpoint is present.",
            "parameter_count": 1311872,
            "version": "astracorenova-mini-v1",
            "checkpoint": str(checkpoint_path),
        })
    try:
        with inference_lock:
            global inference
            if inference is None:
                tokenizer = EnglishBPETokenizer.load(str(tokenizer_directory))
                inference = AstraCoreNovaInference(str(checkpoint_path))
        return jsonify({
            "status": "ready",
            "message": "Local AstraCoreNova checkpoint loaded.",
            "parameter_count": inference.parameter_count,
            "version": inference.version,
            "checkpoint": str(checkpoint_path),
        })
    except Exception as error:
        return jsonify({
            "status": "error",
            "message": str(error),
            "parameter_count": None,
            "version": "astracorenova-mini-v1",
            "checkpoint": str(checkpoint_path),
        }), 500


@app.route("/api/models")
def models():
    return jsonify({
        "profiles": [
            {
                "id": "mini",
                "name": "AstraCoreNova Mini",
                "parameter_count": 1311872,
                "checkpoint_available": checkpoint_path.exists(),
                "status": "ready" if checkpoint_path.exists() else "not_trained",
            },
            {
                "id": "smart-mini",
                "name": "AstraCoreNova Smart Mini",
                "parameter_count": 13767552,
                "checkpoint_available": False,
                "status": "not_trained",
            },
            {
                "id": "1b",
                "name": "AstraCoreNova 1B",
                "parameter_count": 1041852416,
                "checkpoint_available": False,
                "status": "not_trained",
            },
        ]
    })


@app.route("/api/search", methods=["POST"])
def search():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    limit = min(max(int(payload.get("limit", 3)), 1), 5)
    if not query:
        return jsonify({"error": "Search query is required"}), 400

    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
    try:
        request_object = urllib.request.Request(
            url,
            headers={"User-Agent": "AstraCoreNova-Local-Research/1.0"},
            method="GET",
        )
        with urllib.request.urlopen(request_object, timeout=8) as response:
            page = response.read().decode("utf-8", errors="replace")
    except Exception as error:
        return jsonify({
            "offline": True,
            "results": [],
            "message": f"Web search unavailable: {error}",
        })

    results = []
    blocks = re.findall(r'<a rel="nofollow" class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?<a class="result__snippet"[^>]*>(.*?)</a>', page, re.S)
    if not blocks:
        blocks = re.findall(r'<a rel="nofollow" class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, re.S)
    for block in blocks[:limit]:
        href = html.unescape(block[0])
        title = re.sub("<.*?>", "", html.unescape(block[1])).strip()
        snippet = re.sub("<.*?>", "", html.unescape(block[2] if len(block) > 2 else "")).strip()
        parsed = urllib.parse.urlparse(href)
        if parsed.netloc:
            source_url = href
        else:
            source_url = urllib.parse.parse_qs(parsed.query).get("uddg", [href])[0]
        if source_url.startswith("http"):
            results.append({
                "title": title or "Untitled public source",
                "url": html.unescape(source_url),
                "snippet": snippet,
                "retrieved": "local request",
            })
    return jsonify({"offline": False, "results": results})


@app.route("/api/generate", methods=["POST"])
def generate():
    payload = request.get_json(silent=True) or {}
    prompt = str(payload.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "Prompt is required"}), 400
    if not checkpoint_path.exists():
        return jsonify({"error": "Checkpoint missing. Train AstraCoreNova locally before generating."}), 409
    try:
        tokenizer = EnglishBPETokenizer.load(str(tokenizer_directory))
        with inference_lock:
            global inference
            if inference is None:
                inference = AstraCoreNovaInference(str(checkpoint_path))
        engine = inference

        def stream():
            try:
                pieces = engine.generate(
                    tokenizer,
                    prompt,
                    max_tokens=int(payload.get("max_tokens", 64)),
                    temperature=float(payload.get("temperature", 0.8)),
                    top_k=int(payload.get("top_k", 50)),
                    top_p=float(payload.get("top_p", 0.9)),
                    repetition_penalty=float(payload.get("repetition_penalty", 1.1)),
                )
                for piece in pieces:
                    yield f"data: {json.dumps({'token': piece})}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as error:
                yield f"data: {json.dumps({'error': str(error)})}\n\n"

        return Response(stream(), mimetype="text/event-stream")
    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.route("/api/cancel", methods=["POST"])
def cancel():
    with inference_lock:
        if inference is not None:
            inference.cancel()
    return jsonify({"cancelled": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
