import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

DATA_FILE = "StudentPerformanceFactors.csv"


def add_features(X):
    """Same feature engineering as the notebook."""
    X = X.copy()
    X["Attendance_Group"] = pd.cut(
        X["Attendance"], bins=[0, 70, 85, 100],
        labels=["Low_Att", "Medium_Att", "High_Att"]).astype(str)
    X["Study_Hours_Group"] = pd.cut(
        X["Hours_Studied"], bins=[-1, 15, 25, float("inf")],
        labels=["Light", "Moderate", "Heavy"]).astype(str)
    X["Study_Effort"] = X["Hours_Studied"] * X["Attendance"] / 100
    return X


@st.cache_resource(show_spinner="Model train ho raha hai...")
def train_model():
    df = pd.read_csv(DATA_FILE)
    y = (df["Exam_Score"].clip(upper=100) > 67).astype(int)
    X = df.drop(columns="Exam_Score")

    # same 60/20/20 split as the notebook
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1, stratify=y)
    X_train, _, y_train, _ = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=1, stratify=y_temp)

    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    groups = ["Attendance_Group", "Study_Hours_Group"]

    prep = ColumnTransformer([
        ("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(drop="first", handle_unknown="ignore")), cat),
        # fixed order so the same category is dropped as in pd.get_dummies
        ("grp", OneHotEncoder(drop="first", categories=[
            ["Low_Att", "Medium_Att", "High_Att"],
            ["Light", "Moderate", "Heavy"]]), groups),
    ], remainder="passthrough")

    model = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", prep),
        ("lr", LogisticRegression(penalty="l1", C=10, solver="liblinear",
                                  random_state=1)),
    ]).fit(X_train, y_train)

    return model, X, model.score(X_test, y_test)


st.title("Student Performance Prediction")
model, raw, _ = train_model()

# sab time wale fields PER WEEK hain: (label, min, max, default, step)
WEEKLY = {
    "Hours_Studied": ("Study hours (per week)", 0, 56, 20, 1),
    "Sleep_Hours": ("Sleep hours (per week)", 0, 168, 49, 1),
    "Tutoring_Sessions": ("Tutoring sessions (per week)", 0.0, 2.5, 0.25, 0.25),
}
ACTIVITY = [str(n) for n in range(11)] + ["10+"]

with st.form("student"):
    cols = st.columns(2)
    row = {}
    for i, name in enumerate(raw.columns):
        box = cols[i % 2]
        label = name.replace("_", " ")
        if name in WEEKLY:
            label, low, high, default, step = WEEKLY[name]
            row[name] = box.slider(label, low, high, default, step)
        elif name == "Physical_Activity":
            row[name] = box.selectbox("Physical activity hours (per week)",
                                      ACTIVITY, index=3)
        elif pd.api.types.is_numeric_dtype(raw[name]):
            label = {"Attendance": "Attendance (%)",
                     "Previous_Scores": "Previous exam score (out of 100)"}.get(name, label)
            row[name] = box.slider(label, int(raw[name].min()), int(raw[name].max()),
                                   int(raw[name].median()))
        else:
            row[name] = box.selectbox(label, sorted(raw[name].dropna().unique()))
    submitted = st.form_submit_button("Predict")

if submitted:
    # data mein sleep per night aur tutoring per month hai, isliye convert
    row["Sleep_Hours"] = row["Sleep_Hours"] / 7
    row["Tutoring_Sessions"] = row["Tutoring_Sessions"] * 4
    row["Physical_Activity"] = int(row["Physical_Activity"].rstrip("+"))
    # training range se bahar ki value ko nazdeeki limit maana jata hai
    for name in raw.select_dtypes("number").columns:
        row[name] = min(max(row[name], raw[name].min()), raw[name].max())

    p = model.predict_proba(pd.DataFrame([row]))[0, 1]
    if p >= 0.5:
        st.success(f"High performer (probability {p:.1%})")
    else:
        st.warning(f"Low performer (High hone ki probability {p:.1%})")
