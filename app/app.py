from flask import Flask, request, render_template, jsonify

from src.phishing_detector import PhishingDetector

app = Flask(__name__)
detector = PhishingDetector()


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    email_text = ""
    if request.method == "POST":
        email_text = (request.form.get("email_text") or "").strip()
        if email_text:
            result = detector.analyze(email_text)
    return render_template("index.html", result=result, email_text=email_text)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: POST {"email_text": "..."} -> label, confidence, top terms."""
    payload = request.get_json(silent=True) or {}
    email_text = (payload.get("email_text") or "").strip()
    if not email_text:
        return jsonify({"error": "Field 'email_text' is required."}), 400
    return jsonify(detector.analyze(email_text))


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
