# app.py — Flask webhook for Twilio WhatsApp Sandbox
# Heart Disease Predictor using SVM (from mid-project)
# ─────────────────────────────────────────────
# User sends 13 comma-separated heart-disease feature values via WhatsApp.
# The bot replies with the predicted class and confidence.
#
# Example WhatsApp message:
#   63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1
# Expected reply:
#   ✅ Prediction: Heart Disease
#   Class index  : 1
#   Confidence   : 87.50%

import joblib
import numpy as np
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
from preprocessing import parse_features, EXPECTED_COUNT, FEATURE_GUIDE

app = Flask(__name__)

# ── Load model artifacts ONCE at startup ─────────────────────────────────────
model  = joblib.load("artifacts/model.pkl")
scaler = joblib.load("artifacts/scaler.pkl")

# Binary class labels for Heart Disease dataset
CLASS_NAMES = {
    0: "No Heart Disease",
    1: "Heart Disease Detected"
}

# ── WhatsApp Webhook ──────────────────────────────────────────────────────────
@app.route("/whatsapp", methods=["POST"])
def whatsapp_webhook():
    incoming = request.values.get("Body", "").strip()
    sender   = request.values.get("From", "unknown")

    print(f"\n[IN]  {sender}: {incoming}")

    resp = MessagingResponse()

    # ── Handle help / info command ────────────────────────────────────────────
    if incoming.lower() in ("help", "info", "?"):
        help_text = (
            "🫀 *Heart Disease Predictor*\n\n"
            "Send 13 comma-separated values in this order:\n"
            f"{FEATURE_GUIDE}\n\n"
            "Example:\n"
            "63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1"
        )
        resp.message(help_text)
        return str(resp)

    # ── Parse input ───────────────────────────────────────────────────────────
    try:
        features = parse_features(incoming, EXPECTED_COUNT)
    except ValueError as e:
        resp.message(
            f"❌ Input error: {e}\n\n"
            f"Send *{EXPECTED_COUNT}* numbers separated by commas.\n"
            "Type *help* to see the feature order."
        )
        return str(resp)

    # ── Preprocess → Predict ──────────────────────────────────────────────────
    X = np.array(features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    pred  = int(model.predict(X_scaled)[0])
    proba = model.predict_proba(X_scaled)[0]
    conf  = float(proba.max())
    label = CLASS_NAMES.get(pred, str(pred))

    # ── Compose reply ─────────────────────────────────────────────────────────
    icon   = "🔴" if pred == 1 else "🟢"
    answer = (
        f"{icon} *Prediction: {label}*\n"
        f"Class index  : {pred}\n"
        f"Confidence   : {conf:.2%}\n\n"
        "⚠️  This is an ML model output, not medical advice."
    )

    print(f"[OUT] {answer}")
    resp.message(answer)
    return str(resp)


# ── Health check endpoint ─────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health():
    return "Heart Disease Predictor is running ✅", 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
