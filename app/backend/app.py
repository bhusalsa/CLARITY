from flask import Flask, jsonify, render_template, request

app = Flask(__name__, template_folder="../frontend/templates")


# Route 1: Serves the main HTML page
@app.route("/")
def index():
  return render_template("index.html")


# Route 2: Receives JSON from fetch() and returns a JSON response
@app.route("/api/process", methods=["POST"])
def process_data():
  data = request.get_json()  # Extract JSON payload sent from JS
  user_text = data.get("text", "")

  # Process the data in Python
  result = f"Server received: {user_text.upper()}"

  return jsonify({"status": "success", "reply": result})


if __name__ == "__main__":
  app.run(debug=True)