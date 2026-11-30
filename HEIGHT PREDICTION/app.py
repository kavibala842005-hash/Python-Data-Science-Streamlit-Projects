import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Age vs Height | ML Studio",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Age vs Height Prediction")
st.write(
    "Explore the dataset and compare Linear Regression with "
    "Polynomial Regression using a simple interactive ML dashboard."
)

# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Model Settings")
degree = st.sidebar.slider(
    "Polynomial degree",
    min_value=2,
    max_value=10,
    value=2,
    help="Degree 2 creates a quadratic curve; higher degrees can overfit."
)
test_size = st.sidebar.slider(
    "Test data (%)",
    min_value=10,
    max_value=40,
    value=20,
    step=5
)
random_state = st.sidebar.number_input(
    "Random state",
    min_value=0,
    max_value=10000,
    value=42,
    step=1
)

st.sidebar.caption(
    "Tip: Start with degree 2 or 3. A higher degree does not always mean a better model."
)

# ---------------- Data upload ----------------
uploaded_file = st.file_uploader(
    "Upload your CSV file (must contain Age and Height columns)",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read the CSV file: {e}")
        st.stop()
else:
    # The app uses the supplied dataset as its default.
    try:
        df = pd.read_csv("HeightWeightDataset.csv")
    except FileNotFoundError:
        st.info("Upload your CSV file to begin.")
        st.stop()

# ---------------- Validate data ----------------
required_columns = {"Age", "Height"}
if not required_columns.issubset(df.columns):
    st.error("The CSV must contain columns named exactly `Age` and `Height`.")
    st.write("Columns found:", list(df.columns))
    st.stop()

df = df[["Age", "Height"]].copy()
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Height"] = pd.to_numeric(df["Height"], errors="coerce")
original_rows = len(df)
df = df.dropna()
df = df.replace([np.inf, -np.inf], np.nan).dropna()

if len(df) < 5:
    st.error("At least 5 valid rows are needed to train and evaluate the model.")
    st.stop()

if df["Age"].nunique() < 2:
    st.error("Age must contain at least two distinct values.")
    st.stop()

if len(df) < original_rows:
    st.warning(f"Removed {original_rows - len(df)} rows with missing or invalid values.")

# ---------------- Dataset overview ----------------
st.subheader("1. Dataset Overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Valid records", f"{len(df):,}")
m2.metric("Minimum age", f"{df['Age'].min():g}")
m3.metric("Maximum age", f"{df['Age'].max():g}")
m4.metric("Average height", f"{df['Height'].mean():.2f}")

tab_data, tab_eda, tab_model, tab_predict = st.tabs(
    ["📄 Dataset", "🔎 EDA", "🤖 Model Evaluation", "🎯 Predict"]
)

with tab_data:
    st.write("Preview")
    st.dataframe(df, use_container_width=True)
    st.write("Summary statistics")
    st.dataframe(df.describe().T, use_container_width=True)
    st.download_button(
        "Download cleaned dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_height_dataset.csv",
        mime="text/csv"
    )

with tab_eda:
    st.subheader("Age vs Height")
    fig, ax = plt.subplots()
    ax.scatter(df["Age"], df["Height"], alpha=0.8)
    ax.set_xlabel("Age")
    ax.set_ylabel("Height")
    ax.set_title("Age vs Height")
    ax.grid(True, alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    left, right = st.columns(2)
    with left:
        st.write("Age distribution")
        fig, ax = plt.subplots()
        ax.hist(df["Age"], bins=12, edgecolor="black")
        ax.set_xlabel("Age")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.write("Height distribution")
        fig, ax = plt.subplots()
        ax.hist(df["Height"], bins=12, edgecolor="black")
        ax.set_xlabel("Height")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close(fig)

    st.write("Correlation matrix")
    st.dataframe(df.corr(numeric_only=True), use_container_width=True)

# ---------------- Train and evaluate ----------------
X = df[["Age"]]
y = df["Height"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size / 100,
    random_state=int(random_state)
)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_pred = linear_model.predict(X_test)

poly_model = Pipeline([
    ("polynomial_features", PolynomialFeatures(degree=degree, include_bias=False)),
    ("linear_regression", LinearRegression())
])
poly_model.fit(X_train, y_train)
poly_pred = poly_model.predict(X_test)

def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R²": r2_score(actual, predicted)
    }

linear_metrics = metrics(y_test, linear_pred)
poly_metrics = metrics(y_test, poly_pred)

with tab_model:
    st.subheader("2. Model Performance")
    st.caption(
        f"Training records: {len(X_train)} | Testing records: {len(X_test)} | "
        f"Polynomial degree: {degree}"
    )

    comparison = pd.DataFrame(
        [linear_metrics, poly_metrics],
        index=["Linear Regression", f"Polynomial Regression (degree {degree})"]
    )
    st.dataframe(comparison.style.format("{:.4f}"), use_container_width=True)

    st.write("Actual vs Predicted — Test Data")
    result_df = pd.DataFrame({
        "Age": X_test["Age"].to_numpy(),
        "Actual Height": y_test.to_numpy(),
        "Linear Prediction": linear_pred,
        "Polynomial Prediction": poly_pred
    }).sort_values("Age")
    st.dataframe(result_df.style.format({
        "Age": "{:.1f}",
        "Actual Height": "{:.2f}",
        "Linear Prediction": "{:.2f}",
        "Polynomial Prediction": "{:.2f}"
    }), use_container_width=True)

    fig, ax = plt.subplots()
    ax.scatter(X_test["Age"], y_test, label="Actual", alpha=0.85)
    ax.scatter(X_test["Age"], linear_pred, label="Linear prediction", marker="x")
    ax.scatter(X_test["Age"], poly_pred, label="Polynomial prediction", marker="^")
    ax.set_xlabel("Age")
    ax.set_ylabel("Height")
    ax.set_title("Test Set: Actual vs Predicted")
    ax.legend()
    ax.grid(True, alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    # Plot fitted curves across the observed age range
    age_grid = pd.DataFrame({
        "Age": np.linspace(df["Age"].min(), df["Age"].max(), 250)
    })
    linear_curve = linear_model.predict(age_grid)
    poly_curve = poly_model.predict(age_grid)

    fig, ax = plt.subplots()
    ax.scatter(df["Age"], df["Height"], label="Observed data", alpha=0.65)
    ax.plot(age_grid["Age"], linear_curve, label="Linear Regression")
    ax.plot(age_grid["Age"], poly_curve, label=f"Polynomial (degree {degree})")
    ax.set_xlabel("Age")
    ax.set_ylabel("Height")
    ax.set_title("Fitted Regression Curves")
    ax.legend()
    ax.grid(True, alpha=0.25)
    st.pyplot(fig)
    plt.close(fig)

    st.download_button(
        "Download test predictions",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="height_predictions.csv",
        mime="text/csv"
    )

with tab_predict:
    st.subheader("3. Predict Height")
    st.write("Enter an age to get predictions from both trained models.")

    min_age = float(df["Age"].min())
    max_age = float(df["Age"].max())
    age_input = st.number_input(
        "Age",
        min_value=min_age,
        max_value=max_age,
        value=float(df["Age"].median()),
        step=1.0
    )

    prediction_input = pd.DataFrame({"Age": [age_input]})
    p1 = float(linear_model.predict(prediction_input)[0])
    p2 = float(poly_model.predict(prediction_input)[0])

    c1, c2 = st.columns(2)
    c1.metric("Linear Regression", f"{p1:.2f}")
    c2.metric(f"Polynomial Regression (degree {degree})", f"{p2:.2f}")

    st.caption(
        "Predictions are in the same units as the Height column. "
        "This dataset does not include Weight. Predictions are most reliable "
        "within the observed age range and should not be treated as medical estimates."
    )

st.divider()
st.caption(
    "Built with Streamlit, Pandas, Matplotlib and scikit-learn. "
    "Educational demonstration: compare test-set metrics rather than assuming "
    "Polynomial Regression is always better."
)
