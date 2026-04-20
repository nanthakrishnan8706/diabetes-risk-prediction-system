from flask import Flask, render_template, request, redirect, session, jsonify
import numpy as np
import pickle
import os
from functools import wraps
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "diabetes_hackathon_2025")

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

# Feature names (must match training order exactly)
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]

FEATURE_LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Blood Glucose",
    "BloodPressure": "Blood Pressure",
    "SkinThickness": "Skin Thickness",
    "Insulin": "Insulin Level",
    "BMI": "BMI",
    "DiabetesPedigreeFunction": "Diabetes Pedigree",
    "Age": "Age"
}

# ── MongoDB (optional, gracefully degrades) ──────────────────────────────────
# ── MongoDB (secure, no fallback) ──────────────────────────────────
try:
    from pymongo import MongoClient

    MONGO_URI = os.getenv("MONGO_URI")

    if not MONGO_URI:
        raise ValueError("❌ MONGO_URI not set in environment")

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    client.server_info()  # Force connection

    db = client["diabetes_db"]
    users_col = db["users"]
    history_col = db["history"]

    MONGO_AVAILABLE = True
    print("✅ MongoDB Atlas connected")

except Exception as e:
    print(f"❌ MongoDB connection failed: {e}")
    raise e  # STOP app if DB not connected
# ── Storage helpers ───────────────────────────────────────────────────────────
def find_user(username, password=None):
    if MONGO_AVAILABLE:
        q = {"username": username}
        if password:
            q["password"] = password
        return users_col.find_one(q)
    if password:
        return username if _mem_users.get(username) == password else None
    return username if username in _mem_users else None

def create_user(username, password):
    if MONGO_AVAILABLE:
        users_col.insert_one({"username": username, "password": password})
    else:
        _mem_users[username] = password

def user_exists(username):
    if MONGO_AVAILABLE:
        return bool(users_col.find_one({"username": username}))
    return username in _mem_users

def save_history(record):
    if MONGO_AVAILABLE:
        history_col.insert_one(record)
    else:
        _mem_history.append(record)

def get_history(username):
    if MONGO_AVAILABLE:
        return list(history_col.find({"user": username}, {"_id": 0}).sort("_id", -1).limit(20))
    return [r for r in reversed(_mem_history) if r.get("user") == username][:20]

# ── Auth decorator ────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect("/")
        return f(*args, **kwargs)
    return decorated

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect("/dashboard")
    error = None
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "")
        if find_user(u, p):
            session["user"] = u
            return redirect("/dashboard")
        error = "Invalid credentials. Please try again."
    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user" in session:
        return redirect("/dashboard")
    error = None
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "")
        if not u or not p:
            error = "Username and password are required."
        elif user_exists(u):
            error = "Username already taken."
        else:
            create_user(u, p)
            return redirect("/")
    return render_template("register.html", error=error)


@app.route("/dashboard")
@login_required
def dashboard():
    records = get_history(session["user"])
    return render_template("dashboard.html", records=records, username=session["user"])


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        data = [
            float(request.form["preg"]),
            float(request.form["glucose"]),
            float(request.form["bp"]),
            float(request.form["skin"]),
            float(request.form["insulin"]),
            float(request.form["bmi"]),
            float(request.form["dpf"]),
            float(request.form["age"]),
        ]
    except (KeyError, ValueError) as e:
        records = get_history(session["user"])
        return render_template("dashboard.html", error=f"Invalid input: {e}",
                               records=records, username=session["user"])

    import pandas as pd
    arr = pd.DataFrame([data], columns=FEATURES)
    pred = int(model.predict(arr)[0])
    prob = float(model.predict_proba(arr)[0][1])
    result = "High Risk" if pred == 1 else "Low Risk"

    # Real model-based feature importances
    importances = model.feature_importances_
    impact = sorted(
        zip(FEATURES, importances),
        key=lambda x: x[1], reverse=True
    )[:5]
    impact_display = [(FEATURE_LABELS[f], round(v * 100, 1)) for f, v in impact]

    record = {
        "user": session["user"],
        "input": dict(zip(FEATURES, data)),
        "result": result,
        "probability": round(prob * 100, 2),
    }
    save_history(record)
    records = get_history(session["user"])

    return render_template(
        "dashboard.html",
        prediction=result,
        probability=round(prob * 100, 2),
        impacts=impact_display,
        records=records,
        username=session["user"],
        submitted_data=dict(zip(FEATURES, data)),
    )


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)