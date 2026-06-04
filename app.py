import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MultiLabelBinarizer

app = Flask(__name__)

# ── Custom transformer (must be defined before loading the pickle) ──────────
class SkillBinarizer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.mlb = MultiLabelBinarizer()

    def fit(self, X, y=None):
        skills_split = X["primary_skills"].apply(
            lambda s: [skill.strip() for skill in s.split(",")]
        )
        self.mlb.fit(skills_split)
        return self

    def transform(self, X):
        skills_split = X["primary_skills"].apply(
            lambda s: [skill.strip() for skill in s.split(",")]
        )
        return self.mlb.transform(skills_split)


# ── Load model ───────────────────────────────────────────────────────────────
pipe = joblib.load("freelancer_rate_income_linear.pkl")


# ── Feature engineering (mirrors training notebook) ─────────────────────────
def prepare_input(data_dict: dict) -> pd.DataFrame:
    platform_map = {
        "Upwork": "Upwork_Fiverr",
        "Fiverr": "Upwork_Fiverr",
        "LinkedIn": "Lindin_Toptal",
        "Toptal": "Lindin_Toptal",
    }
    data_dict["primary_platform"] = platform_map.get(
        data_dict["primary_platform"], data_dict["primary_platform"]
    )

    category_map = {
        "DevOps": "DevOps_Mobile",
        "Mobile Development": "DevOps_Mobile",
        "Web Development": "Web_UI",
        "UI/UX Design": "Web_UI",
    }
    data_dict["category"] = category_map.get(
        data_dict["category"], data_dict["category"]
    )

    country_map = {
        "Mexico": "50-70", "Brazil": "50-70", "Ukraine": "50-70", "Colombia": "50-70",
        "South Africa": "<50", "Philippines": "<50", "India": "<50", "Nigeria": "<50", "China": "<50",
        "Romania": "70-80", "Poland": "70-80", "Argentina": "70-80",
        "Israel": "110-130", "UAE": "110-130", "Japan": "110-130", "Canada": "110-130", "France": "110-130",
        "Germany": "140-150", "UK": "140-150",
        "US": "150-170", "Switzerland": "150-170", "Australia": "150-170",
    }
    data_dict["country"] = country_map.get(data_dict["country"], data_dict["country"])

    return pd.DataFrame([data_dict])


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        input_df = prepare_input(payload)
        prediction = pipe.predict(input_df)
        hourly_rate, annual_income = prediction[0]
        return jsonify({
            "hourly_rate_usd": round(float(hourly_rate), 2),
            "annual_income_usd": round(float(annual_income), 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
