import os
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/baseline", methods=["POST"])
def baseline_route():
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400
    from baseline import get_baseline_answer
    result = get_baseline_answer(query)
    return jsonify(result)


@app.route("/rag", methods=["POST"])
def rag_route():
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400
    try:
        from rag_pipeline import get_rag_answer
        result = get_rag_answer(query)
        result.pop("chunks", None)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/agritrust", methods=["POST"])
def agritrust_route():
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400
    try:
        from validation import get_agritrust_answer
        result = get_agritrust_answer(query)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "app": "AgriTrustLLM"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
