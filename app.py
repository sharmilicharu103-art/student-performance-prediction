
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict the final student grade using Machine Learning.")

uploaded_file = st.file_uploader(
    "Upload Student Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file, sep=";")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("Dataset Shape:", df.shape)

    if "G3" not in df.columns:
        st.error("Dataset must contain G3 column.")
        st.stop()

    df = df.drop_duplicates()

    X = df.drop(columns=["G1", "G2", "G3"], errors="ignore")
    y = df["G3"]

    if X.empty:
        st.error("No input features available.")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numerical_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }

    if st.button("Train Models"):

        results = {}
        trained_models = {}

        for name, algorithm in models.items():

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", algorithm)
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            mse = mean_squared_error(y_test, predictions)

            results[name] = mse
            trained_models[name] = pipeline

        best_model_name = min(results, key=results.get)
        best_model = trained_models[best_model_name]

        st.session_state["best_model"] = best_model
        st.session_state["feature_columns"] = list(X.columns)
        st.session_state["numerical_columns"] = list(numerical_columns)
        st.session_state["categorical_columns"] = list(categorical_columns)
        st.session_state["dataset"] = df
        st.session_state["results"] = results
        st.session_state["y_test"] = y_test
        st.session_state["y_pred"] = best_model.predict(X_test)

        joblib.dump(best_model, "student_model.pkl")

        st.success("Models trained successfully!")

    if "results" in st.session_state:

        st.subheader("Model Comparison")

        result_df = pd.DataFrame({
            "Model": list(st.session_state["results"].keys()),
            "Mean Squared Error": list(st.session_state["results"].values())
        })

        st.dataframe(result_df, use_container_width=True)

        best_name = min(
            st.session_state["results"],
            key=st.session_state["results"].get
        )

        st.success(f"Best Model: {best_name}")

        y_test = st.session_state["y_test"]
        y_pred = st.session_state["y_pred"]

        st.subheader("Model Evaluation")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "MAE",
            f"{mean_absolute_error(y_test, y_pred):.2f}"
        )

        col2.metric(
            "RMSE",
            f"{np.sqrt(mean_squared_error(y_test, y_pred)):.2f}"
        )

        col3.metric(
            "R2 Score",
            f"{r2_score(y_test, y_pred):.2f}"
        )

        st.subheader("Actual vs Predicted Grades")

        fig, ax = plt.subplots()

        ax.scatter(y_test, y_pred)
        ax.set_xlabel("Actual Grades")
        ax.set_ylabel("Predicted Grades")
        ax.set_title("Actual vs Predicted")

        st.pyplot(fig)

        st.subheader("Predict Student Final Grade")

        with st.form("prediction_form"):

            input_data = {}

            for col in st.session_state["feature_columns"]:

                if col in st.session_state["numerical_columns"]:

                    default_value = float(
                        st.session_state["dataset"][col].median()
                    )

                    input_data[col] = st.number_input(
                        col,
                        value=default_value
                    )

                else:

                    options = sorted(
                        st.session_state["dataset"][col]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    input_data[col] = st.selectbox(
                        col,
                        options
                    )

            submitted = st.form_submit_button("Predict Final Grade")

        if submitted:

            input_df = pd.DataFrame(
                [input_data],
                columns=st.session_state["feature_columns"]
            )

            prediction = st.session_state["best_model"].predict(
                input_df
            )[0]

            st.success(
                f"Predicted Final Grade (G3): {prediction:.2f}"
            )

else:
    st.info("Please upload the student-mat.csv dataset to continue.")
