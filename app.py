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
    """Apply the same feature engineering used in the project notebook."""
    X = X.copy()

    X["Attendance_Group"] = pd.cut(
        X["Attendance"],
        bins=[0, 70, 85, 100],
        labels=["Low_Att", "Medium_Att", "High_Att"]
    ).astype(str)

    X["Study_Hours_Group"] = pd.cut(
        X["Hours_Studied"],
        bins=[-1, 15, 25, float("inf")],
        labels=["Light", "Moderate", "Heavy"]
    ).astype(str)

    X["Study_Effort"] = X["Hours_Studied"] * X["Attendance"] / 100

    return X


@st.cache_resource(show_spinner="Training the model...")
def train_model():
    df = pd.read_csv(DATA_FILE)

    # 1 = High Performer (Exam_Score > 67), 0 = Low Performer (Exam_Score <= 67)
    y = (df["Exam_Score"].clip(upper=100) > 67).astype(int)
    X = df.drop(columns="Exam_Score")

    # Same 60/20/20 split used in the notebook
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1, stratify=y
    )
    X_train, _, y_train, _ = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=1, stratify=y_temp
    )

    num = X.select_dtypes("number").columns.tolist()
    cat = [column for column in X.columns if column not in num]
    groups = ["Attendance_Group", "Study_Hours_Group"]

    prep = ColumnTransformer(
        [
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(drop="first", handle_unknown="ignore")
                ),
                cat
            ),
            (
                "grp",
                OneHotEncoder(
                    drop="first",
                    categories=[
                        ["Low_Att", "Medium_Att", "High_Att"],
                        ["Light", "Moderate", "Heavy"]
                    ],
                    handle_unknown="ignore"
                ),
                groups
            )
        ],
        remainder="passthrough"
    )

    model = Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("prep", prep),
            (
                "lr",
                LogisticRegression(
                    penalty="l1",
                    C=10,
                    solver="liblinear",
                    random_state=1
                )
            )
        ]
    ).fit(X_train, y_train)

    return model, X, model.score(X_test, y_test)


st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")
st.title("Student Performance Prediction")

model, raw, _ = train_model()

st.caption(
    "Enter information using the past month's data where applicable. "
    "Weekly values should be entered as weekly averages."
)

# Dataset units:
# - Hours_Studied: hours per week
# - Sleep_Hours: average hours per night
# - Tutoring_Sessions: sessions per month
# - Physical_Activity: average hours per week
# The app asks for these same units, so no conversion is needed.

ACTIVITY_OPTIONS = list(range(11)) + ["10+"]


with st.form("student"):
    columns = st.columns(2)
    row = {}

    for i, name in enumerate(raw.columns):
        box = columns[i % 2]
        label = name.replace("_", " ")

        if name == "Hours_Studied":
            row[name] = box.slider(
                "Average study hours per week",
                min_value=int(raw[name].min()),
                max_value=int(raw[name].max()),
                value=int(raw[name].median()),
                help="Enter the average number of hours studied per week during the past month."
            )

        elif name == "Sleep_Hours":
            row[name] = box.slider(
                "Average sleep hours per night",
                min_value=int(raw[name].min()),
                max_value=int(raw[name].max()),
                value=int(raw[name].median()),
                help="Enter the average number of hours slept each night during the past month."
            )

        elif name == "Tutoring_Sessions":
            row[name] = box.number_input(
                "Tutoring sessions during the past month",
                min_value=0,
                max_value=max(20, int(raw[name].max())),
                value=int(raw[name].median()),
                step=1,
                help="Enter the total number of tutoring sessions attended during the past month."
            )

        elif name == "Physical_Activity":
            selected_activity = box.selectbox(
                "Average physical activity hours per week",
                ACTIVITY_OPTIONS,
                index=3,
                help="Enter the average number of hours spent on physical activity per week during the past month."
            )
            row[name] = 10 if selected_activity == "10+" else int(selected_activity)

        elif name == "Attendance":
            row[name] = box.slider(
                "Attendance during the past month (%)",
                min_value=0,
                max_value=100,
                value=int(raw[name].median()),
                help="Enter the percentage of classes attended during the past month."
            )

        elif name == "Previous_Scores":
            row[name] = box.slider(
                "Score in the most recent previous exam (out of 100)",
                min_value=int(raw[name].min()),
                max_value=int(raw[name].max()),
                value=int(raw[name].median()),
                help="Enter the score from the most recent exam taken before the exam being predicted."
            )

        elif pd.api.types.is_numeric_dtype(raw[name]):
            row[name] = box.slider(
                label,
                int(raw[name].min()),
                int(raw[name].max()),
                int(raw[name].median())
            )

        else:
            options = sorted(raw[name].dropna().unique().tolist())
            row[name] = box.selectbox(label, options)

    submitted = st.form_submit_button("Predict")


if submitted:
    # Convert the selected values to the same data types used by the dataset.
    for name in raw.select_dtypes("number").columns:
        row[name] = min(max(row[name], raw[name].min()), raw[name].max())

    input_data = pd.DataFrame([row], columns=raw.columns)
    probability = model.predict_proba(input_data)[0, 1]

    if probability >= 0.5:
        st.success(f"High Performer (probability: {probability:.1%})")
    else:
        st.warning(
            f"Low Performer (probability of being a High Performer: {probability:.1%})"
        )
