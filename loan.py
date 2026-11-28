
import os
import numpy as np
import pandas as pd

from flask import Flask, request, render_template_string

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. FLASK APPLICATION
# ==========================================

app = Flask(__name__)

# ==========================================
# 2. GENERATE LOAN DATASET
# ==========================================

def generate_dataset(rows=1200):

    np.random.seed(42)

    income = np.random.randint(12000, 150000, rows)

    loan_amount = np.random.randint(30000, 900000, rows)

    credit_history = np.random.choice(
        ["Good", "Average", "Poor"],
        rows,
        p=[0.52, 0.30, 0.18]
    )

    employment_status = np.random.choice(
        ["Employed", "Self-employed", "Unemployed"],
        rows,
        p=[0.65, 0.25, 0.10]
    )

    debt_to_income = np.clip(
        np.random.normal(32, 17, rows),
        2, 95
    ).round(1)

    previous_defaults = np.random.choice(
        [0, 1, 2, 3],
        rows,
        p=[0.78, 0.14, 0.06, 0.02]
    )

    loan_term = np.random.choice(
        [12, 24, 36, 48, 60],
        rows
    )

    # Risk score calculation

    score = (
        (credit_history == "Poor") * 2.2 +
        (credit_history == "Average") * 0.8 +
        (employment_status == "Unemployed") * 1.6 +
        (employment_status == "Self-employed") * 0.45 +
        (debt_to_income > 45) * 1.5 +
        (debt_to_income > 65) * 1.0 +
        (previous_defaults > 0) * 1.6 +
        (previous_defaults > 1) * 1.0 +
        (loan_amount / (income * 12) > 0.6) * 1.1
    )

    risk_category = np.where(
        score >= 3.2,
        "High Risk",
        "Low Risk"
    )

    # Add 7% random label noise

    flip = np.random.random(rows) < 0.07

    risk_category[flip] = np.where(
        risk_category[flip] == "High Risk",
        "Low Risk",
        "High Risk"
    )

    dataset = pd.DataFrame({

        "income": income,
        "loan_amount": loan_amount,
        "credit_history": credit_history,
        "employment_status": employment_status,
        "debt_to_income": debt_to_income,
        "previous_defaults": previous_defaults,
        "loan_term_months": loan_term,
        "risk_category": risk_category

    })

    dataset.to_csv("loan_dataset.csv", index=False)

    return dataset


# ==========================================
# 3. LOAD AND PREPROCESS DATA
# ==========================================

if os.path.exists("loan_dataset.csv"):

    data = pd.read_csv("loan_dataset.csv")

else:

    data = generate_dataset()

FEATURES = [
    "income",
    "loan_amount",
    "credit_history",
    "employment_status",
    "debt_to_income",
    "previous_defaults",
    "loan_term_months"
]

NUMERIC = [
    "income",
    "loan_amount",
    "debt_to_income",
    "previous_defaults",
    "loan_term_months"
]

CATEGORICAL = [
    "credit_history",
    "employment_status"
]

X = data[FEATURES]
y = data["risk_category"]

# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y

)

# ==========================================
# 5. DATA PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer([

    ("numeric", "passthrough", NUMERIC),

    ("categorical",
     OneHotEncoder(handle_unknown="ignore"),
     CATEGORICAL)

])

# ==========================================
# 6. DECISION TREE MODEL
# ==========================================

model = Pipeline([

    ("preprocessing", preprocessor),

    ("classifier", DecisionTreeClassifier(

        criterion="gini",
        max_depth=5,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42

    ))

])

# Train model

model.fit(X_train, y_train)

# ==========================================
# 7. MODEL EVALUATION
# ==========================================

y_pred = model.predict(X_test)

accuracy = round(
    accuracy_score(y_test, y_pred) * 100, 2
)

precision = round(
    precision_score(
        y_test,
        y_pred,
        pos_label="High Risk",
        zero_division=0
    ) * 100, 2
)

recall = round(
    recall_score(
        y_test,
        y_pred,
        pos_label="High Risk",
        zero_division=0
    ) * 100, 2
)

f1 = round(
    f1_score(
        y_test,
        y_pred,
        pos_label="High Risk",
        zero_division=0
    ) * 100, 2
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Low Risk", "High Risk"]
)

low_count = int((y == "Low Risk").sum())
high_count = int((y == "High Risk").sum())

# ==========================================
# 8. WEBSITE DESIGN
# ==========================================

HTML = """
<!DOCTYPE html>
<html>
<head>

<title>Loan Risk Classification System</title>

<meta name="viewport" content="width=device-width, initial-scale=1">

<style>

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: Arial, sans-serif;
    background: #f3f6fc;
    color: #17233a;
}

.container {
    width: 92%;
    max-width: 1200px;
    margin: auto;
}

header {
    background: #172b4d;
    color: white;
    padding: 22px;
}

header h1 {
    font-size: 25px;
}

header p {
    color: #bdcbe5;
    margin-top: 6px;
}

.hero {
    background: linear-gradient(120deg, #172b4d, #4268e8);
    color: white;
    padding: 45px 35px;
    border-radius: 15px;
    margin: 25px 0;
}

.hero h2 {
    font-size: 34px;
    margin-bottom: 15px;
}

.hero p {
    line-height: 1.7;
    color: #dce5f7;
    max-width: 700px;
}

.section-title {
    margin: 25px 0 15px;
    font-size: 23px;
}

.metrics {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 15px;
}

.card {
    background: white;
    padding: 22px;
    border-radius: 12px;
    box-shadow: 0 3px 12px #0000000a;
}

.card p {
    color: #77839a;
    font-size: 13px;
}

.card h2 {
    margin-top: 12px;
    font-size: 28px;
    color: #4268e8;
}

.main-grid {
    display: grid;
    grid-template-columns: 1.3fr 0.7fr;
    gap: 20px;
    margin-top: 25px;
}

.form-card {
    background: white;
    padding: 25px;
    border-radius: 12px;
}

.form-card h2 {
    margin-bottom: 20px;
}

.form-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 15px;
}

label {
    display: block;
    font-weight: bold;
    font-size: 13px;
    margin-bottom: 7px;
}

input, select {
    width: 100%;
    padding: 12px;
    border: 1px solid #dce2ec;
    border-radius: 7px;
    margin-top: 7px;
    background: #fafbfe;
    font-size: 14px;
}

button {
    width: 100%;
    background: #4268e8;
    color: white;
    border: none;
    padding: 14px;
    margin-top: 20px;
    border-radius: 8px;
    font-size: 15px;
    font-weight: bold;
    cursor: pointer;
}

button:hover {
    background: #294fc9;
}

.result {
    margin-top: 20px;
    padding: 20px;
    border-radius: 10px;
}

.low {
    background: #e6f8f0;
    color: #137b57;
}

.high {
    background: #fff0f0;
    color: #bd3448;
}

.result h2 {
    margin: 10px 0;
}

.result p {
    margin-top: 8px;
}

.side-card {
    background: white;
    padding: 25px;
    border-radius: 12px;
}

.side-card h3 {
    margin-bottom: 18px;
}

.distribution {
    margin: 18px 0;
    line-height: 2.5;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 15px;
    font-size: 13px;
}

th, td {
    border: 1px solid #e4e9f0;
    padding: 12px;
    text-align: center;
}

th {
    background: #edf2fc;
}

.dataset {
    background: white;
    padding: 25px;
    border-radius: 12px;
    margin: 25px 0;
}

.table-wrap {
    overflow-x: auto;
}

.dataset table {
    min-width: 750px;
}

.sample-buttons {
    display: flex;
    gap: 10px;
    margin-top: 15px;
}

.sample-buttons button {
    font-size: 12px;
    padding: 10px;
    margin: 0;
}

footer {
    text-align: center;
    color: #7c879a;
    padding: 25px;
    font-size: 13px;
}

@media(max-width: 850px) {

    .metrics {
        grid-template-columns: 1fr 1fr;
    }

    .main-grid {
        grid-template-columns: 1fr;
    }

}

@media(max-width: 500px) {

    .container {
        width: 94%;
    }

    .hero {
        padding: 28px 20px;
    }

    .hero h2 {
        font-size: 26px;
    }

    .form-grid {
        grid-template-columns: 1fr;
    }

    .metrics {
        gap: 9px;
    }

    .card {
        padding: 14px;
    }

    .card h2 {
        font-size: 22px;
    }

    .sample-buttons {
        flex-direction: column;
    }

}

</style>

</head>

<body>

<header>

<div class="container">

<h1>LoanLens | Loan Risk Classification</h1>

<p>Machine Learning Based Financial Risk Analysis</p>

</div>

</header>

<div class="container">

<section class="hero">

<h2>Loan Risk Classification System</h2>

<p>
This system uses a Decision Tree Machine Learning
algorithm to classify loan applicants into Low Risk
and High Risk categories based on income, loan amount,
credit history, employment status and repayment records.
</p>

</section>

<h2 class="section-title">Model Performance</h2>

<div class="metrics">

<div class="card">
<p>Accuracy</p>
<h2>{{ accuracy }}%</h2>
</div>

<div class="card">
<p>Precision</p>
<h2>{{ precision }}%</h2>
</div>

<div class="card">
<p>Recall</p>
<h2>{{ recall }}%</h2>
</div>

<div class="card">
<p>F1 Score</p>
<h2>{{ f1 }}%</h2>
</div>

</div>

<div class="main-grid">

<div class="form-card">

<h2>Applicant Information</h2>

<form method="POST">

<div class="form-grid">

<div>
<label>Monthly Income (₹)</label>
<input type="number" name="income"
value="{{ values.income if values else 45000 }}"
min="1" required>
</div>

<div>
<label>Loan Amount (₹)</label>
<input type="number" name="loan_amount"
value="{{ values.loan_amount if values else 250000 }}"
min="1" required>
</div>

<div>
<label>Credit History</label>
<select name="credit_history">

{% for option in ["Good", "Average", "Poor"] %}
<option value="{{ option }}"
{% if values and values.credit_history == option %}selected{% endif %}>
{{ option }}
</option>
{% endfor %}

</select>
</div>

<div>
<label>Employment Status</label>
<select name="employment_status">

{% for option in ["Employed", "Self-employed", "Unemployed"] %}
<option value="{{ option }}"
{% if values and values.employment_status == option %}selected{% endif %}>
{{ option }}
</option>
{% endfor %}

</select>
</div>

<div>
<label>Debt-to-Income Ratio (%)</label>
<input type="number" name="debt_to_income"
value="{{ values.debt_to_income if values else 28 }}"
min="0" max="100" step="0.1" required>
</div>

<div>
<label>Previous Defaults</label>
<input type="number" name="previous_defaults"
value="{{ values.previous_defaults if values else 0 }}"
min="0" required>
</div>

<div>
<label>Loan Term (Months)</label>
<select name="loan_term_months">

{% for option in [12, 24, 36, 48, 60] %}
<option value="{{ option }}"
{% if values and values.loan_term_months == option|string %}selected{% endif %}>
{{ option }} Months
</option>
{% endfor %}

</select>
</div>

</div>

<button type="submit">Predict Loan Risk →</button>

</form>

{% if result %}

{% if result.error %}

<div class="result high">
<h3>{{ result.error }}</h3>
</div>

{% else %}

<div class="result {{ 'high' if result.category == 'High Risk' else 'low' }}">

<h3>Prediction Result</h3>

<h2>{{ result.category }}</h2>

<p>
Model confidence: {{ result.confidence }}%
</p>

<p>
{% if result.category == 'High Risk' %}
The applicant has been classified as High Risk by the model.
{% else %}
The applicant has been classified as Low Risk by the model.
{% endif %}
</p>

<p><small>{{ result.note }}</small></p>

</div>

{% endif %}

{% endif %}

<div class="sample-buttons">

<button type="button" onclick="fillSample('low')">
Test Low Risk Profile
</button>

<button type="button" onclick="fillSample('high')">
Test High Risk Profile
</button>

</div>

</div>

<div class="side-card">

<h3>Dataset Overview</h3>

<div class="distribution">

<p> Total Records: <b>{{ total }}</b></p>

<p> Low Risk: <b>{{ low_count }}</b></p>

<p> High Risk: <b>{{ high_count }}</b></p>

</div>

<h3>Confusion Matrix</h3>

<table>

<tr>
<th>Actual / Predicted</th>
<th>Low Risk</th>
<th>High Risk</th>
</tr>

<tr>
<th>Low Risk</th>
<td>{{ cm[0][0] }}</td>
<td>{{ cm[0][1] }}</td>
</tr>

<tr>
<th>High Risk</th>
<td>{{ cm[1][0] }}</td>
<td>{{ cm[1][1] }}</td>
</tr>

</table>

<h3 style="margin-top:25px;">Features Used</h3>

<p>✓ Income</p>
<p>✓ Loan Amount</p>
<p>✓ Credit History</p>
<p>✓ Employment Status</p>
<p>✓ Debt-to-Income Ratio</p>
<p>✓ Previous Defaults</p>
<p>✓ Loan Term</p>

</div>

</div>

<section class="dataset">

<h2>Dataset Preview</h2>

<div class="table-wrap">

<table>

<tr>
<th>Income</th>
<th>Loan Amount</th>
<th>Credit History</th>
<th>Employment</th>
<th>DTI</th>
<th>Defaults</th>
<th>Term</th>
<th>Risk Category</th>
</tr>

{% for row in preview %}

<tr>
<td>{{ row.income }}</td>
<td>{{ row.loan_amount }}</td>
<td>{{ row.credit_history }}</td>
<td>{{ row.employment_status }}</td>
<td>{{ row.debt_to_income }}</td>
<td>{{ row.previous_defaults }}</td>
<td>{{ row.loan_term_months }}</td>
<td>{{ row.risk_category }}</td>
</tr>

{% endfor %}

</table>

</div>

</section>

</div>

<footer>

<p>Loan Risk Classification System | Decision Tree ML Project</p>

<p>Educational demonstration using synthetic data.</p>

</footer>

<script>

function fillSample(type) {

    const low = {
        income: 80000,
        loan_amount: 150000,
        credit_history: "Good",
        employment_status: "Employed",
        debt_to_income: 15,
        previous_defaults: 0,
        loan_term_months: 24
    };

    const high = {
        income: 18000,
        loan_amount: 700000,
        credit_history: "Poor",
        employment_status: "Unemployed",
        debt_to_income: 75,
        previous_defaults: 2,
        loan_term_months: 60
    };

    const profile = type === "low" ? low : high;

    Object.keys(profile).forEach(function(key) {

        document.querySelector('[name="' + key + '"]').value =
            profile[key];

    });

}

</script>

</body>
</html>
"""

# ==========================================
# 9. PREDICTION ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    values = None

    if request.method == "POST":

        try:

            values = {
                "income": request.form["income"],
                "loan_amount": request.form["loan_amount"],
                "credit_history": request.form["credit_history"],
                "employment_status": request.form["employment_status"],
                "debt_to_income": request.form["debt_to_income"],
                "previous_defaults": request.form["previous_defaults"],
                "loan_term_months": request.form["loan_term_months"]
            }

            # Convert input into DataFrame

            applicant = pd.DataFrame([{

                "income": float(values["income"]),
                "loan_amount": float(values["loan_amount"]),
                "credit_history": values["credit_history"],
                "employment_status": values["employment_status"],
                "debt_to_income": float(values["debt_to_income"]),
                "previous_defaults": int(values["previous_defaults"]),
                "loan_term_months": int(values["loan_term_months"])

            }])

            # Predict risk

            prediction = model.predict(applicant)[0]

            probabilities = model.predict_proba(applicant)[0]

            classes = list(model.classes_)

            confidence = round(
                probabilities[classes.index(prediction)] * 100,
                2
            )

            result = {
                "category": prediction,
                "confidence": confidence,
                "note": "This prediction is for educational demonstration only."
            }

        except (ValueError, KeyError, TypeError):

            result = {
                "error": "Invalid input. Please check all applicant details."
            }

    return render_template_string(

        HTML,

        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,

        cm=cm.tolist(),

        total=len(data),
        low_count=low_count,
        high_count=high_count,

        preview=data.head(6).to_dict(orient="records"),

        result=result,
        values=values

    )


# ==========================================
# 10. RUN WEBSITE
# ==========================================

if __name__ == "__main__":

    print("\n===================================")
    print("LOAN RISK CLASSIFICATION SYSTEM")
    print("===================================")

    print("Decision Tree Model Trained Successfully!")

    print("Accuracy:", accuracy, "%")
    print("Precision:", precision, "%")
    print("Recall:", recall, "%")
    print("F1 Score:", f1, "%")

    print("\nWebsite running at:")
    print("http://127.0.0.1:5000")

    app.run(debug=True)
