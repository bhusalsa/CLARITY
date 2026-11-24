import json

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from PIL import UnidentifiedImageError

from clarity.config import CARDS, DATA
from clarity.pipeline import identify

app = Flask(__name__, template_folder="../frontend/templates")

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp"}

def to_plain(result):
    """Turn NumPy numbers into plain Python ones so the result converts to JSON."""
    return json.loads(json.dumps(result, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/upload", methods=["POST"])
def upload():
    file = request.files.get("file")
    if file is None or file.filename == "":
        return jsonify({"error": "no file uploaded"}), 400

    if file.mimetype not in ALLOWED_TYPES:
        return jsonify({"error": "please upload a PNG, JPEG or WebP image"}), 400

    try:
        result = identify(file.read(), debug=True)
    except UnidentifiedImageError:                 # not a readable image: the upload's fault
        return jsonify({"error": "could not read that file as an image"}), 400
    except Exception as error:                     # anything else is a problem on our side
        app.logger.exception("identify failed")
        return jsonify({"error": f"server error while identifying the card: {error}"}), 500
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
    warm_up()
    app.run(debug=False)
