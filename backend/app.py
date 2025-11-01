from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
import sqlite3
import pandas as pd
from sklearn.linear_model import LinearRegression
from transformers import pipeline
import os

# --- Flask app setup ---
app = Flask(__name__)
CORS(app)

# --- Environment setup ---
os.environ["TRANSFORMERS_NO_TF_WARNING"] = "1"
os.environ["USE_TF"] = "0"

# --- Paths ---
DB_PATH = 'chatbot.db'
SPENDING_MODEL_PATH = 'models/spending_model.pkl'

# --- Load models ---
try:
    spending_model = pickle.load(open(SPENDING_MODEL_PATH, 'rb'))
except Exception as e:
    print("⚠️ Warning: Spending model not loaded:", e)

# --- Load Hugging Face intent model ---
intent_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

# --- Intent examples for classification ---
possible_intents = {
    "greeting": [
        "hello", "hi", "hey", "good morning", "good evening", "what's up", "wassup", "yo"
    ],
    "check_balance": [
        "check my balance", "wallet balance", "money left", "how much money do I have", "current balance"
    ],
    "spending_analysis": [
        "predict next month spending", "food expenses", "shopping expenses",
        "groceries budget", "analyze my spendings", "travel cost prediction",
        "forecast next month expenses", "spending prediction"
    ],
}


# --- Helper functions ---
def classify_intent_with_nlu(user_text):
    """
    Uses zero-shot classification to detect user intent.
    """
    candidate_labels = list(possible_intents.keys())
    result = intent_model(user_text, candidate_labels)
    intent = result["labels"][0]
    return intent


def get_user_transactions(user_id=1):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(f"SELECT * FROM transactions WHERE user_id={user_id}", conn)
    conn.close()
    return df


def get_wallet_balance(user_id=1):
    df = get_user_transactions(user_id)
    if df.empty:
        return 0.0
    return df['amount'].sum()


def predict_next_month_spending(user_id=1):
    df = get_user_transactions(user_id)
    if df.empty:
        return "No transaction data available."

    predictions = {}
    categories = df['category'].unique()

    for cat in categories:
        cat_df = df[df['category'] == cat].copy()
        cat_df['day'] = pd.to_datetime(cat_df['date']).dt.day
        X = cat_df['day'].values.reshape(-1, 1)
        y = cat_df['amount'].values
        model = LinearRegression()
        model.fit(X, y)
        days_next_month = np.arange(1, 32).reshape(-1, 1)
        pred = model.predict(days_next_month)
        predictions[cat] = pred.sum()

    normal_budget = 15000
    reply = "📊 Next month predicted spending:\n"
    for cat, amt in predictions.items():
        if amt > normal_budget:
            reply += f"{cat}: ₹{amt:.2f} ⚠️ High spending! Consider cutting back.\n"
        else:
            reply += f"{cat}: ₹{amt:.2f} ✅ Looks good.\n"
    return reply


def predict_next_month_spending_for_category(category=None, user_id=1):
    df = get_user_transactions(user_id)
    if df.empty:
        return "No transaction data available."

    if not category:
        return predict_next_month_spending(user_id=user_id)

    cat_df = df[df['category'] == category].copy()
    if cat_df.empty:
        return f"No transaction data for {category}."

    cat_df['day'] = pd.to_datetime(cat_df['date']).dt.day
    X = cat_df['day'].values.reshape(-1, 1)
    y = cat_df['amount'].values
    model = LinearRegression()
    model.fit(X, y)
    days_next_month = np.arange(1, 32).reshape(-1, 1)
    pred = model.predict(days_next_month)
    total_next_month = pred.sum()

    normal_budget = 15000
    suggestion = (
        f"⚠️ Predicted spending for {category} is high: ₹{total_next_month:.2f}. Try saving more next month."
        if total_next_month > normal_budget
        else f"✅ {category} spending is normal: ₹{total_next_month:.2f}."
    )

    return f"{category.capitalize()}: ₹{total_next_month:.2f}\n{suggestion}"


# --- Routes ---
@app.route("/")
def home():
    return "💸 AI Financial Chatbot Backend is running!"


@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        text = data.get("message", "").lower()

        intent = classify_intent_with_nlu(text)

        # --- Response logic ---
        if intent == "check_balance":
            reply = f"Your wallet balance is ₹{get_wallet_balance():.2f}."

        elif intent == "spending_analysis":
            category = None
            for c in ["food", "shopping", "groceries", "travel"]:
                if c in text:
                    category = c
                    break
            reply = predict_next_month_spending_for_category(category)

        elif intent == "greeting":
            reply = "Bagunnavaaaa!!!"

        else:
            reply = "I'm still learning! Could you rephrase that for me?"

        return jsonify({"reply": reply, "intent": intent})

    except Exception as e:
        print("❌ Backend error:", e)
        return jsonify({"reply": "An internal error occurred.", "intent": "error"}), 500


# --- Run server ---
if __name__ == "__main__":
    app.run(debug=True)
