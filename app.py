import streamlit as st
import pandas as pd
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Intrusion Detection Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# ================= CUSTOM CSS =================
st.markdown("""P
<style>
.stApp {
    background-color: #0e1117;
}
section[data-testid="stSidebar"] {
    background-color: #161b22;
}
.stButton > button {
    width: 100%;
    border-radius: 6px;
    height: 3em;
    background-color: #e63946;
    color: white;
    font-weight: bold;
}
div[data-testid="stMetric"] {
    background-color: #1a1c24;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #00d4ff;
}
</style>
""", unsafe_allow_html=True)

# ================= SESSION STATE =================
defaults = {
    "model": None,
    "features": None,
    "mappings": None,
    "medians": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ================= HELPER FUNCTIONS =================
def clean_columns(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()
    return df


def fit_preprocessor(X):
    X = X.copy()
    mappings = {}
    medians = {}

    for col in X.columns:

        if (
            X[col].dtype == "object"
            or isinstance(X[col].dtype, pd.CategoricalDtype)
            or X[col].dtype == "bool"
        ):
            values = X[col].fillna("Missing").astype(str)
            categories = sorted(values.unique())

            mapping = {
                value: index
                for index, value in enumerate(categories)
            }

            mappings[col] = mapping
            X[col] = values.map(mapping).astype("int32")

        else:
            numeric = pd.to_numeric(X[col], errors="coerce")
            median = numeric.median()

            if pd.isna(median):
                median = 0.0

            medians[col] = float(median)
            X[col] = numeric.fillna(median).astype("float32")

    return X, mappings, medians


def transform_data(X, features, mappings, medians):
    X = clean_columns(X)

    for col in features:
        if col not in X.columns:
            X[col] = np.nan

    X = X[features].copy()

    for col in features:

        if col in mappings:
            values = X[col].fillna("Missing").astype(str)

            X[col] = (
                values.map(mappings[col])
                .fillna(-1)
                .astype("int32")
            )

        else:
            numeric = pd.to_numeric(X[col], errors="coerce")

            X[col] = numeric.fillna(
                medians.get(col, 0.0)
            ).astype("float32")

    return X


def describe_prediction(label):
    value = str(label).strip().lower()

    normal_terms = [
        "normal", "benign", "safe", "legitimate"
    ]

    if value in ["0", "0.0", "false"]:
        return "Normal Traffic"

    if value in ["1", "1.0", "true"]:
        return "Attack Traffic"

    if any(term in value for term in normal_terms):
        return "Normal Traffic"

    return f"Predicted Class: {label}"


# ================= SIDEBAR =================
with st.sidebar:

    st.title("🛡️ Admin Panel")

    st.info(
        "Upload a labeled training CSV. "
        "Target column must be named 'label'."
    )

    train_file = st.file_uploader(
        "Upload TRAIN CSV",
        type=["csv"],
        key="training_csv"
    )

    if train_file is not None:

        if st.button("TRAIN MODEL"):

            try:
                train_df = pd.read_csv(train_file)
                train_df = clean_columns(train_df)

                if "label" not in train_df.columns:
                    st.error("Target column 'label' is missing.")

                elif train_df.empty:
                    st.error("Training CSV is empty.")

                else:
                    train_df = train_df.dropna(subset=["label"])

                    X_raw = train_df.drop(columns=["label"])
                    y = train_df["label"]

                    if X_raw.empty:
                        st.error("No feature columns found.")

                    elif y.nunique() < 2:
                        st.error(
                            "Training data must contain "
                            "at least two classes."
                        )

                    else:
                        X_train, mappings, medians = (
                            fit_preprocessor(X_raw)
                        )

                        model = LGBMClassifier(
                            n_estimators=150,
                            learning_rate=0.08,
                            num_leaves=31,
                            random_state=42,
                            class_weight="balanced",
                            verbosity=-1
                        )

                        model.fit(X_train, y)

                        st.session_state.model = model
                        st.session_state.features = (
                            X_train.columns.tolist()
                        )
                        st.session_state.mappings = mappings
                        st.session_state.medians = medians

                        st.success("Model trained successfully!")

                        st.write(
                            f"Training rows: {len(X_train):,}"
                        )

                        st.write(
                            f"Features: {len(X_train.columns)}"
                        )

                        st.write(
                            f"Classes: {list(model.classes_)}"
                        )

            except Exception as error:
                st.error(f"Training failed: {error}")


# ================= MAIN DASHBOARD =================
st.title("🛡️ \Intrusion Detection Dashboard")

st.subheader("Intrusion Detection System")

st.markdown("---")

if st.session_state.model is None:

    st.warning(
        "Upload your training dataset in the sidebar "
        "and click TRAIN MODEL."
    )

    st.markdown("""
    ### Dataset Requirements

    Your training CSV must contain:

    - Network traffic feature columns
    - A target column named `label`
    - At least two different classes

    Example labels: `0`, `1`, `BENIGN`, `ATTACK`
    """)

else:

    st.success("Detection Model is Ready!")

    tab1, tab2 = st.tabs([
        "🔍 Manual Inspection",
        "📂 Batch Processing (CSV)"
    ])

    # ================= TAB 1: MANUAL INSPECTION =================
    with tab1:

        st.subheader("Network Traffic Analysis")

        features = st.session_state.features
        mappings = st.session_state.mappings
        medians = st.session_state.medians

        display_features = features[:12]

        if len(features) > 12:
            st.caption(
                f"Showing 12 of {len(features)} features. "
                "Remaining features use their training defaults."
            )

        input_data = {}

        cols = st.columns(3)

        for i, feature in enumerate(display_features):

            with cols[i % 3]:

                if feature in mappings:

                    options = list(
                        mappings[feature].keys()
                    )

                    if not options:
                        options = ["Missing"]

                    input_data[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options,
                        key=f"manual_{feature}"
                    )

                else:

                    default_value = float(
                        medians.get(feature, 0.0)
                    )

                    input_data[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=default_value,
                        key=f"manual_{feature}"
                    )

        if st.button(
            "🚨 RUN THREAT DETECTION",
            key="manual_predict"
        ):

            try:

                full_input = {}

                for feature in features:

                    if feature in mappings:
                        full_input[feature] = "Missing"

                    else:
                        full_input[feature] = (
                            medians.get(feature, 0.0)
                        )

                full_input.update(input_data)

                manual_df = pd.DataFrame([full_input])

                prepared = transform_data(
                    manual_df,
                    features,
                    mappings,
                    medians
                )

                prediction = (
                    st.session_state.model.predict(prepared)[0]
                )

                result = describe_prediction(prediction)

                if result == "Normal Traffic":

                    st.success(
                        "### ✅ STATUS: SYSTEM SECURE"
                    )

                elif result == "Attack Traffic":

                    st.error(
                        "### 🚨 ALERT: MALICIOUS ACTIVITY DETECTED"
                    )

                else:

                    st.warning(f"### {result}")

                st.write(
                    f"Model Output: **{prediction}**"
                )

                probabilities = (
                    st.session_state.model.predict_proba(prepared)[0]
                )

                probability_df = pd.DataFrame({
                    "Class": st.session_state.model.classes_,
                    "Probability": probabilities
                })

                probability_df["Probability"] = (
                    probability_df["Probability"] * 100
                )

                st.subheader("Prediction Confidence")

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

            except Exception as error:

                st.error(f"Prediction failed: {error}")


    # ================= TAB 2: BATCH PROCESSING =================
    with tab2:

        st.subheader("Batch Network Traffic Analysis")

        test_file = st.file_uploader(
            "Upload TEST CSV",
            type=["csv"],
            key="test_csv"
        )

        if test_file is not None:

            if st.button(
                "ANALYZE TEST CSV",
                key="batch_predict"
            ):

                try:

                    test_df = pd.read_csv(test_file)
                    test_df = clean_columns(test_df)

                    if "label" in test_df.columns:

                        y_true = test_df["label"].copy()

                        X_test_raw = test_df.drop(
                            columns=["label"]
                        )

                    else:

                        y_true = None
                        X_test_raw = test_df.copy()

                    X_test = transform_data(
                        X_test_raw,
                        st.session_state.features,
                        st.session_state.mappings,
                        st.session_state.medians
                    )

                    predictions = (
                        st.session_state.model.predict(X_test)
                    )

                    result_df = pd.DataFrame({
                        "Predicted Label": predictions,
                        "Traffic Result": [
                            describe_prediction(p)
                            for p in predictions
                        ]
                    })

                    st.subheader("Prediction Preview")

                    st.dataframe(
                        result_df.head(30),
                        use_container_width=True
                    )

                    # ================= METRICS =================
                    if y_true is not None:

                        st.subheader("Performance Metrics")

                        accuracy = accuracy_score(
                            y_true,
                            predictions
                        )

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                                "Model Accuracy",
                                f"{accuracy * 100:.2f}%"
                            )

                        with col2:
                            st.metric(
                                "Total Test Rows",
                                f"{len(y_true):,}"
                            )

                        st.subheader("Classification Report")

                        report = classification_report(
                            y_true,
                            predictions,
                            zero_division=0
                        )

                        st.code(report)

                        st.subheader("Confusion Matrix")

                        labels = sorted(
                            pd.Series(y_true).unique(),
                            key=str
                        )

                        matrix = confusion_matrix(
                            y_true,
                            predictions,
                            labels=labels
                        )

                        matrix_df = pd.DataFrame(
                            matrix,
                            index=[
                                f"Actual {label}"
                                for label in labels
                            ],
                            columns=[
                                f"Predicted {label}"
                                for label in labels
                            ]
                        )

                        st.dataframe(
                            matrix_df,
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No label column found. "
                            "Predictions are displayed without metrics."
                        )

                    # ================= DOWNLOAD =================
                    csv_output = result_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Predictions CSV",
                        data=csv_output,
                        file_name="intrusion_detection_predictions.csv",
                        mime="text/csv"
                    )

                    st.success(
                        "Batch Analysis Completed Successfully!"
                    )

                except Exception as error:

                    st.error(
                        f"Batch analysis failed: {error}"
                    )


# ================= FOOTER =================
st.markdown("---")

st.caption(
    "Intrusion Detection Dashboard | Intelligent Intrusion Detection System"
)