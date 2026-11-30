import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import hashlib
import io

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ---------------- Page Configuration ----------------

st.set_page_config(
    page_title="Handwritten Digit Classification",
    page_icon="✍️",
    layout="wide"
)

st.title("✍️ Handwritten Digit Classification")

st.write(
    "A Machine Learning application using Random Forest "
    "to classify handwritten digits from 28 × 28 pixel images."
)

# ---------------- Sidebar Navigation ----------------

st.sidebar.title("🔍 Navigation")

page = st.sidebar.radio(
    "Choose an Option",
    [
        "🏠 Home",
        "📋 Dataset",
        "🖼️ Image Visualization",
        "🤖 Model Training",
        "📊 Model Evaluation",
        "🔮 Digit Prediction"
    ]
)

st.sidebar.info(
    "Upload train.csv with one Label column "
    "and 784 pixel columns."
)

# ---------------- Session State ----------------

defaults = {
    "train_df": None,
    "model": None,
    "X_test": None,
    "y_test": None,
    "y_pred": None,
    "accuracy": None,
    "train_file_signature": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------- Data Loading ----------------

st.sidebar.subheader("📁 Upload Dataset")

train_file = st.sidebar.file_uploader(
    "Upload train.csv",
    type=["csv"],
    key="train_upload"
)

if train_file is not None:

    try:
        file_bytes = train_file.getvalue()

        file_signature = hashlib.sha256(
            file_bytes
        ).hexdigest()

        # Load only when a new file is uploaded
        if (
            file_signature
            != st.session_state.train_file_signature
        ):

            st.session_state.train_df = pd.read_csv(
                io.BytesIO(file_bytes)
            )

            st.session_state.train_file_signature = (
                file_signature
            )

            # Reset old model only for a new dataset
            st.session_state.model = None
            st.session_state.X_test = None
            st.session_state.y_test = None
            st.session_state.y_pred = None
            st.session_state.accuracy = None

            st.sidebar.success(
                "Dataset uploaded successfully!"
            )

    except Exception as error:
        st.sidebar.error(
            f"Could not read CSV: {error}"
        )

# ---------------- Model Training Function ----------------

def train_model(X_train, y_train, n_estimators):

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model

# ---------------- Home Page ----------------

if page == "🏠 Home":

    st.subheader(
        "Welcome to Handwritten Digit Classification"
    )

    st.write(
        """
        This project recognizes handwritten digits using
        a Random Forest Classifier.

        Each image contains 784 pixel values
        (28 × 28 pixels).

        The model predicts a digit from 0 to 9.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Random Forest")
    col2.metric("Image Size", "28 × 28")
    col3.metric("Classes", "0–9")

    st.markdown("### Project Workflow")

    st.markdown(
        """
        1. Upload the training dataset.
        2. Explore the dataset.
        3. Visualize handwritten digit images.
        4. Separate features and target labels.
        5. Split training and testing data.
        6. Train the Random Forest model.
        7. Evaluate model accuracy.
        8. Predict handwritten digits.
        """
    )

    st.info(
        "Start by uploading your train.csv file "
        "in the sidebar."
    )

# ---------------- Dataset Page ----------------

elif page == "📋 Dataset":

    st.subheader("📋 Dataset Overview")

    data = st.session_state.train_df

    if data is None:

        st.warning(
            "Please upload train.csv using the sidebar."
        )

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Total Rows",
            f"{data.shape[0]:,}"
        )

        col2.metric(
            "Total Columns",
            f"{data.shape[1]:,}"
        )

        st.markdown("### First Five Rows")

        st.dataframe(
            data.head(),
            use_container_width=True
        )

        st.markdown("### Dataset Information")

        info_df = pd.DataFrame({
            "Column": data.columns,
            "Data Type": data.dtypes.astype(str).values,
            "Missing Values": data.isnull().sum().values
        })

        st.dataframe(
            info_df,
            use_container_width=True
        )

        label_col = next(
            (
                c for c in data.columns
                if str(c).lower() == "label"
            ),
            None
        )

        if label_col is not None:

            st.markdown("### Digit Distribution")

            st.bar_chart(
                data[label_col].value_counts().sort_index()
            )

# ---------------- Image Visualization ----------------

elif page == "🖼️ Image Visualization":

    st.subheader(
        "🖼️ Handwritten Digit Image Visualization"
    )

    data = st.session_state.train_df

    if data is None:

        st.warning(
            "Please upload train.csv using the sidebar."
        )

    else:

        label_col = next(
            (
                c for c in data.columns
                if str(c).lower() == "label"
            ),
            None
        )

        if label_col is None:

            st.error(
                "The training CSV must contain a label column."
            )

        elif data.shape[1] - 1 != 784:

            st.error(
                "Expected 785 pixel columns "
                "plus one label column."
            )

        elif data.empty:

            st.error("The dataset is empty.")

        else:

            idx = st.slider(
                "Select an image row",
                min_value=0,
                max_value=len(data) - 1,
                value=0
            )

            row = data.iloc[idx]

            image = row.drop(
                labels=[label_col]
            ).to_numpy(
                dtype=np.float32
            ).reshape(28, 28)

            fig, ax = plt.subplots()

            ax.imshow(
                image,
                cmap="gray"
            )

            ax.axis("off")

            ax.set_title(
                f"Actual Digit: {row[label_col]}"
            )

            st.pyplot(fig)

            plt.close(fig)

# ---------------- Model Training ----------------

elif page == "🤖 Model Training":

    st.subheader("🤖 Random Forest Model Training")

    data = st.session_state.train_df

    if data is None:

        st.warning(
            "Please upload train.csv using the sidebar."
        )

    else:

        label_col = next(
            (
                c for c in data.columns
                if str(c).lower() == "label"
            ),
            None
        )

        if label_col is None:

            st.error(
                "The training CSV must contain a label column."
            )

        elif data.empty:

            st.error("The dataset is empty.")

        elif data.isnull().any().any():

            st.error(
                "The dataset contains missing values. "
                "Please clean the dataset."
            )

        elif data.shape[1] - 1 != 784:

            st.error(
                "Expected 785 pixel columns "
                "plus one label column."
            )

        else:

            n_estimators = st.slider(
                "Number of Random Forest trees",
                min_value=10,
                max_value=200,
                value=100,
                step=10
            )

            test_size = st.slider(
                "Test data percentage",
                min_value=10,
                max_value=40,
                value=30,
                step=5
            )

            if st.button(
                "🚀 Train Model",
                type="primary"
            ):

                try:

                    X = data.drop(
                        columns=[label_col]
                    ).to_numpy(
                        dtype=np.float32
                    )

                    y = data[label_col].to_numpy()

                    X_train, X_test, y_train, y_test = (
                        train_test_split(
                            X,
                            y,
                            test_size=test_size / 100,
                            random_state=42,
                            stratify=y
                        )
                    )

                    with st.spinner(
                        "Training Random Forest model..."
                    ):

                        model = train_model(
                            X_train,
                            y_train,
                            n_estimators
                        )

                        y_pred = model.predict(X_test)

                    # Save trained model in session state

                    st.session_state.model = model

                    st.session_state.X_test = X_test

                    st.session_state.y_test = y_test

                    st.session_state.y_pred = y_pred

                    st.session_state.accuracy = (
                        accuracy_score(y_test, y_pred)
                    )

                    st.success(
                        "Model trained successfully!"
                    )

                    st.metric(
                        "Model Accuracy",
                        f"{st.session_state.accuracy * 100:.2f}%"
                    )

                    st.write(
                        f"Training samples: {len(X_train):,}"
                    )

                    st.write(
                        f"Testing samples: {len(X_test):,}"
                    )

                except ValueError as error:

                    st.error(
                        f"Training failed. Check your dataset: {error}"
                    )

                except Exception as error:

                    st.error(
                        f"Unexpected training error: {error}"
                    )

            # Show saved model status

            if st.session_state.model is not None:

                st.success(
                    "A trained model is available. "
                    "You can now open Model Evaluation "
                    "or Digit Prediction."
                )

# ---------------- Model Evaluation ----------------

elif page == "📊 Model Evaluation":

    st.subheader("📊 Model Evaluation")

    if st.session_state.model is None:

        st.warning(
            "Model not trained yet. "
            "Open the Model Training page and click "
            "the Train Model button."
        )

    else:

        st.success(
            "Trained model loaded successfully!"
        )

        st.metric(
            "Model Accuracy",
            f"{st.session_state.accuracy * 100:.2f}%"
        )

        cm = confusion_matrix(
            st.session_state.y_test,
            st.session_state.y_pred
        )

        fig, ax = plt.subplots(figsize=(9, 7))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        ax.set_title("Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        st.pyplot(fig)

        plt.close(fig)

        st.markdown("### Classification Report")

        report = classification_report(
            st.session_state.y_test,
            st.session_state.y_pred,
            output_dict=True,
            zero_division=0
        )

        st.dataframe(
            pd.DataFrame(report).transpose(),
            use_container_width=True
        )

# ---------------- Digit Prediction ----------------

elif page == "🔮 Digit Prediction":

    st.subheader("🔮 Predict Handwritten Digits")

    if st.session_state.model is None:

        st.warning(
            "Model not trained yet. "
            "Open the Model Training page and click "
            "the Train Model button before prediction."
        )

    else:

        st.success(
            "Trained model is ready for prediction!"
        )

        st.write(
            "Upload a test.csv file containing "
            "784 pixel columns and no label column."
        )

        test_file = st.file_uploader(
            "Upload test.csv",
            type=["csv"],
            key="test_upload"
        )

        if test_file is not None:

            try:

                test_df = pd.read_csv(test_file)

                if test_df.empty:

                    st.error(
                        "The test dataset is empty."
                    )

                elif test_df.shape[1] != 784:

                    st.error(
                        f"Expected 785 pixel columns, "
                        f"found {test_df.shape[1]}."
                    )

                elif test_df.isnull().any().any():

                    st.error(
                        "The test dataset contains missing values."
                    )

                else:

                    predictions = (
                        st.session_state.model.predict(
                            test_df.to_numpy(
                                dtype=np.float32
                            )
                        )
                    )

                    results = pd.DataFrame({
                        "ImageId": np.arange(
                            1,
                            len(predictions) + 1
                        ),
                        "Label": predictions
                    })

                    st.success(
                        "Prediction completed successfully!"
                    )

                    st.markdown("### Prediction Results")

                    st.dataframe(
                        results.head(20),
                        use_container_width=True
                    )

                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download results.csv",
                        data=csv_data,
                        file_name="results.csv",
                        mime="text/csv"
                    )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

# ---------------- Sidebar Footer ----------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "Handwritten Digit Classification | "
    "Streamlit + Scikit-learn"
)