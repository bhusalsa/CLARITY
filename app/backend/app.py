import io
import json
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from clarity.config import CARDS, DATA, ROOT
from clarity.pipeline import identify

app = Flask(__name__, template_folder="../frontend/templates")

guess = ['temp','temp','temp']
ALLOWED_TYPES = {"image/png", "image/jpeg"}

def to_plain(result):
    """Turn NumPy numbers into plain Python ones so the result converts to JSON."""
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/message")
def get_message():
    return jsonify({"message": str(guess)})

@app.route("/api/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "no file uploaded"}), 400
    
    if file.mimetype not in ALLOWED_TYPES:
        return jsonify({"error": "please upload a PNG or JPEG image"}), 400

    try:
        result = identify(file.read())
    except Exception as error:                     # e.g. a corrupt image
        return jsonify({"error": f"could not process the image: {error}"}), 400
    return jsonify(to_plain(result))

@app.route("/card-image/<path:image_path>")
def card_image(image_path):
    """Serve a reference card image, only from data/images/."""
    if not image_path.startswith("images/"):
        abort(404)
    return send_from_directory(DATA, image_path)    # refuses paths that escape DATA

def warm_up():
    """Load CLIP, the index and OCR once, so the first real upload isn't slow."""
    import pandas as pd
    first = pd.read_parquet(CARDS)["local_image_path"].dropna().iloc[0]
    identify(DATA / first)
    print("Models loaded.")

if __name__ == "__main__":
    app.run(debug=True)