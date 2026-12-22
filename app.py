import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


# Same 3 new features as in the notebook
def add_features(data):
    data["Attendance_Group"] = pd.cut(data["Attendance"], bins=[0, 70, 85, 100],
                                      labels=["Low_Att", "Medium_Att", "High_Att"])
    data["Study_Hours_Group"] = pd.cut(data["Hours_Studied"], bins=[0, 15, 25, 50],
                                       labels=["Light", "Moderate", "Heavy"])
    data["Study_Effort"] = data["Hours_Studied"] * data["Attendance"] / 100
    return data


# Load the data and train the final model (runs once)
@st.cache_resource
def train_model():
    df = pd.read_csv("StudentPerformanceFactors.csv")
    y = (df["Exam_Score"].clip(upper=100) > 67).astype(int)
    raw = df.drop(columns=["Exam_Score"])
    X = add_features(raw.copy())

    # Same split as the notebook
    X_temp, _, y_temp, _ = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
    X_train, _, y_train, _ = train_test_split(X_temp, y_temp, test_size=0.25,
                                              random_state=1, stratify=y_temp)

    # Fill missing values using the training data only
    miss = ["Teacher_Quality", "Parental_Education_Level", "Distance_from_Home"]
    imp = SimpleImputer(strategy="most_frequent")
    X.loc[X_train.index, miss] = imp.fit_transform(X_train[miss].astype(object))
    others = X.index.difference(X_train.index)
    X.loc[others, miss] = imp.transform(X.loc[others, miss].astype(object))

    # Turn text columns into 0/1 columns
    X_enc = pd.get_dummies(X, drop_first=True, dtype=int)

    model = LogisticRegression(penalty="l1", C=10, solver="liblinear", random_state=1)
    model.fit(X_enc.loc[X_train.index], y_train)
    return model, X_enc.columns, raw


model, columns, raw = train_model()

st.title("Student Performance Predictor")
st.write("Predicts whether a student will score above 67 (High) or not (Low).")

# One input for each column
values = {}
for col in raw.columns:
    label = col.replace("_", " ")
    if pd.api.types.is_numeric_dtype(raw[col]):
        values[col] = st.slider(label, int(raw[col].min()), int(raw[col].max()),
                                int(raw[col].median()))
    else:
        values[col] = st.selectbox(label, sorted(raw[col].dropna().unique()))

if st.button("Predict"):
    row = add_features(pd.DataFrame([values]))
    row = pd.get_dummies(row, dtype=int).reindex(columns=columns, fill_value=0)
    prob = model.predict_proba(row)[0, 1]
    if prob >= 0.5:
        st.success(f"High performer (probability {prob:.0%})")
    else:
        st.error(f"Low performer (probability of High: {prob:.0%})")
