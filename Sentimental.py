from flask import Flask, request, jsonify
from transformers import pipeline
from pymongo import MongoClient
import matplotlib.pyplot as plt
import os

# -------------------- Flask App --------------------
app = Flask(__name__)

# -------------------- MongoDB --------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["sentiment_db"]
collection = db["reviews"]

# -------------------- Load Sentiment Model --------------------
sentiment_model = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)

# Label mapping for the model
label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

# -------------------- Home Route --------------------
@app.route("/")
def home():
    return """
    <h2>AI-Based Sentiment Analyzer</h2>
    <form method="POST" action="/analyze">
        <textarea name="text" rows="5" cols="50" placeholder="Enter review or comment"></textarea><br><br>
        <input type="submit" value="Analyze Sentiment">
    </form>
    <br>
    <a href="/report">View Sentiment Report</a>
    """

# -------------------- Analyze Sentiment --------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    text = request.form.get("text")

    if not text:
        return "No text provided!"

    result = sentiment_model(text)[0]
    sentiment = label_map[result["label"]]
    score = round(result["score"], 3)

    # Store in MongoDB
    collection.insert_one({
        "text": text,
        "sentiment": sentiment,
        "score": score
    })

    return f"""
    <h3>Analysis Result</h3>
    <p><b>Text:</b> {text}</p>
    <p><b>Sentiment:</b> {sentiment}</p>
    <p><b>Confidence Score:</b> {score}</p>
    <a href="/">Go Back</a>
    """

# -------------------- Visualization Report --------------------
@app.route("/report")
def report():
    data = list(collection.find())

    positive = sum(1 for d in data if d["sentiment"] == "Positive")
    negative = sum(1 for d in data if d["sentiment"] == "Negative")
    neutral = sum(1 for d in data if d["sentiment"] == "Neutral")

    labels = ["Positive", "Negative", "Neutral"]
    values = [positive, negative, neutral]

    # Plot
    plt.figure()
    plt.pie(values, labels=labels, autopct="%1.1f%%")
    plt.title("Sentiment Analysis Report")

    if not os.path.exists("static"):
        os.makedirs("static")

    plt.savefig("static/sentiment_report.png")
    plt.close()

    return """
    <h2>Sentiment Report</h2>
    <img src="/static/sentiment_report.png" width="400">
    <br><br>
    <a href="/">Go Back</a>
    """

# -------------------- Run App --------------------
if __name__ == "__main__":
    app.run(debug=True)
