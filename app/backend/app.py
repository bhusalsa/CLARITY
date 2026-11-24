import io
from flask import Flask, jsonify, render_template, request, send_file

app = Flask(__name__, template_folder="../frontend/templates")

guess = ['temp','temp','temp']

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/message")
def get_message():
    return jsonify({"message": str(guess)})


@app.route("/api/upload", methods=["POST"])
def upload_image():
    if "image" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["image"]

    if file.filename == "" or not file.filename.lower().endswith(".png"):
        return jsonify({"error": "Please upload a valid PNG file"}), 400

    # Read the uploaded file into an in-memory byte stream
    img_bytes = io.BytesIO(file.read())
    img_bytes.seek(0)

    
    guess[0] = "uploaded"
    # Send the binary image back to the browser
    
    return send_file(img_bytes, mimetype="image/png")

if __name__ == "__main__":
    app.run(debug=True)