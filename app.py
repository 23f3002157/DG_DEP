"""
app.py — GRU MCQ Solver
GET  /        → frontend
GET  /health  → status
POST /predict → inference
"""

import os, sys, json, string
import numpy as np
import torch
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder="static")
CORS(app)

OPTION_COLS = ["A", "B", "C", "D", "E"]
IDX2LABEL   = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}
MAX_LENGTH  = 200
DEVICE      = torch.device("cpu")
CHKPT       = os.environ.get("MODEL_PATH", "checkpoints/gru")

sys.path.insert(0, CHKPT)
from gru_model import GRUMCQModel

print("Loading vocab...")
with open(os.path.join(CHKPT, "vocab.json")) as f:
    word2idx = json.load(f)
print(f"Vocab: {len(word2idx)}")

print("Loading GRU...")
model = GRUMCQModel(
    vocab_size=len(word2idx),
    embed_dim=192,       # ← was 256
    hidden_dim=384,      # ← was 512
    num_layers=3,
    num_heads=4,
    dropout=0.0,
    pad_idx=0,
).to(DEVICE)
model.load_state_dict(
    torch.load(os.path.join(CHKPT, "best_model.pt"), map_location=DEVICE)
)
model.eval()
print("Ready.")

def encode(text):
    text   = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()[:MAX_LENGTH]
    ids    = [word2idx.get(t, 1) for t in tokens]
    ids   += [0] * (MAX_LENGTH - len(ids))
    return ids

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "GRU"})

@app.route("/predict", methods=["POST"])
def predict():
    data    = request.get_json()
    prompt  = data.get("prompt", "").strip()
    options = [data.get(c, "").strip() for c in OPTION_COLS]
    if not prompt:
        return jsonify({"error": "prompt required"}), 400
    if any(o == "" for o in options):
        return jsonify({"error": "all 5 options required"}), 400

    ids = torch.tensor([[encode(prompt + " " + o) for o in options]], dtype=torch.long)
    with torch.no_grad():
        logits = model(ids)[0].numpy()

    probs  = np.exp(logits) / np.exp(logits).sum()
    ranked = np.argsort(logits)[::-1]
    scores = [{"option": IDX2LABEL[int(i)], "logit": round(float(logits[i]), 4),
                "probability": round(float(probs[i]), 4)} for i in ranked]
    return jsonify({"top3": [s["option"] for s in scores[:3]], "scores": scores})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))