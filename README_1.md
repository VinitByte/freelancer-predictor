# 💼 FreelanceIQ — Rate & Income Predictor

A machine learning web app that predicts a freelancer's **hourly rate** and **estimated annual income** based on their profile. Built with Flask and a trained Linear Regression pipeline.

---

## 🚀 Live Demo

> Deploy on [Render](https://render.com) or [Railway](https://railway.app) (see deployment section below).

---

## 📁 Project Structure

```
freelancer-predictor/
├── app.py                          # Flask API + feature engineering
├── freelancer_rate_income_linear.pkl  # Trained ML pipeline (joblib)
├── templates/
│   └── index.html                  # Frontend UI
├── requirements.txt
├── Procfile                        # For Render / Railway / Heroku
└── .gitignore
```

---

## 🧠 Model

- **Algorithm**: Linear Regression (multi-output)
- **Targets**: `hourly_rate_usd`, `annual_income_usd`
- **Features**: category, primary skills, years of experience, experience level, region, country, education, primary platform
- **Preprocessing**: custom `SkillBinarizer` (MultiLabelBinarizer), feature merging for platform / category / country

---

## ⚙️ Local Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/freelancer-predictor.git
cd freelancer-predictor

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## 🌐 API Usage

**POST** `/predict`

```json
{
  "category": "Web Development",
  "primary_skills": "Python, React",
  "years_experience": 5,
  "experience_level": "mid",
  "region": "South Asia",
  "country": "India",
  "education": "Bachelor",
  "primary_platform": "Fiverr"
}
```

**Response**:
```json
{
  "hourly_rate_usd": 8.66,
  "annual_income_usd": 9436.25
}
```

---

## ☁️ Deploy on Render (Free)

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repo
4. Set:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
5. Click **Deploy** — done!

---

## 📊 Dataset

Based on the `freelincing.csv` dataset with ~1000 freelancer records covering 20+ countries, 10 job categories, and 4 experience levels.

---

## 📄 License

MIT
