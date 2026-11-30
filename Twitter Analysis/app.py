
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="wide"
)

st.title("🐦 Twitter Sentiment Analysis")
st.write("Analyze Twitter data using Machine Learning and NLP")

# --------------------------------
# LOAD DATASET
# --------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(
        "twitter.csv",
        header=None,
        encoding="cp1252"
    )

    df.columns = [
        "sentiment",
        "tweet_id",
        "date",
        "query",
        "user",
        "text"
    ]

    return df

df = load_data()

# --------------------------------
# DATA PREPROCESSING
# --------------------------------

df.dropna(subset=["text"], inplace=True)

df["sentiment"] = pd.to_numeric(
    df["sentiment"], errors="coerce"
)

df.dropna(subset=["sentiment"], inplace=True)

df = df[df["sentiment"].isin([0, 2, 4])].copy()

df["sentiment_label"] = df["sentiment"].map({
    0: "Negative",
    2: "Neutral",
    4: "Positive"
})

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text

df["clean_text"] = df["text"].apply(clean_text)

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Tweet Analysis",
        "Word Cloud",
        "Sentiment Prediction",
        "Model Performance"
    ]
)

# --------------------------------
# MACHINE LEARNING MODEL
# --------------------------------

@st.cache_resource
def train_model(texts, labels):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2
    )

    X = vectorizer.fit_transform(texts)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return (
        vectorizer,
        model,
        y_test,
        predictions,
        accuracy
    )


# --------------------------------
# DATA CLEANING FUNCTION
# --------------------------------

def clean_dataset(data):

    cleaned_df = data.copy()

    # Remove Missing Values
    cleaned_df.dropna(
        subset=["text", "sentiment"],
        inplace=True
    )

    # Remove Duplicate Rows
    cleaned_df.drop_duplicates(
        inplace=True
    )

    # Remove Empty Tweets
    cleaned_df = cleaned_df[
        cleaned_df["text"].astype(str).str.strip() != ""
    ].copy()

    # Clean Tweet Text
    cleaned_df["text"] = cleaned_df["text"].apply(clean_text)

    # Remove Empty Cleaned Text
    cleaned_df = cleaned_df[
        cleaned_df["text"].str.strip() != ""
    ].copy()

    # Reset Index
    cleaned_df.reset_index(
        drop=True,
        inplace=True
    )

    return cleaned_df

# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.header("📊 Twitter Analytics Dashboard")

    total = len(df)

    positive = len(
        df[df["sentiment"] == 4]
    )

    negative = len(
        df[df["sentiment"] == 0]
    )

    neutral = len(
        df[df["sentiment"] == 2]
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Tweets", total)
    c2.metric("Positive Tweets", positive)
    c3.metric("Negative Tweets", negative)
    c4.metric("Neutral Tweets", neutral)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Sentiment Distribution")

        sentiment_counts = df[
            "sentiment_label"
        ].value_counts()

        fig, ax = plt.subplots()

        ax.pie(
            sentiment_counts,
            labels=sentiment_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        st.subheader("Tweet Count" )

        fig, ax = plt.subplots()

        sns.countplot(
            data=df,
            x="sentiment_label",
            hue="sentiment_label",
            legend=False,
            ax=ax
        )

        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Number of Tweets")

        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Dataset Preview")

    st.dataframe(
        df[["sentiment_label", "user", "text"]].head(20),
        use_container_width=True
    )

# --------------------------------
# TWEET ANALYSIS
# --------------------------------

elif page == "Tweet Analysis":

    st.header("🔎 Explore Tweets")

    selected = st.multiselect(
        "Select Sentiment",
        ["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative"]
    )

    keyword = st.text_input("Search Tweet Keyword")

    filtered = df[
        df["sentiment_label"].isin(selected)
    ]

    if keyword:
        filtered = filtered[
            filtered["text"].str.contains(
                keyword,
                case=False,
                na=False
            )
        ]

    st.write("Total Matching Tweets:", len(filtered))

    st.dataframe(
        filtered[
            ["sentiment_label", "user", "text"]
        ],
        use_container_width=True
    )

    st.download_button(
        "Download Tweets",
        filtered.to_csv(index=False).encode("utf-8"),
        "twitter_analysis.csv",
        "text/csv"
    )




# --------------------------------
# WORD CLOUD
# --------------------------------

elif page == "Word Cloud":

    st.header("☁️ Twitter Word Cloud")

    all_text = " ".join(
        df["clean_text"].astype(str)
    )

    if all_text.strip():

        wordcloud = WordCloud(
            width=1200,
            height=500,
            background_color="white",
            max_words=150
        ).generate(all_text)

        fig, ax = plt.subplots(
            figsize=(14, 6)
        )

        ax.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)



# --------------------------------
# SENTIMENT PREDICTION
# --------------------------------

elif page == "Sentiment Prediction":

    st.header("🤖 Tweet Sentiment Prediction")

    tweet = st.text_area(
        "Enter your Twitter Post",
        placeholder="Enter your tweet here..."
        )

    if st.button("Analyze Sentiment"):

        if tweet.strip():

            with st.spinner("Analyzing Tweet..."):

                vectorizer, model, _, _, _ = train_model(
                    df["clean_text"].tolist(),
                    df["sentiment"].tolist()
            )

            tweet_vector = vectorizer.transform(
                [clean_text(tweet)]
            )

            prediction = model.predict(
                tweet_vector
            )[0]

            sentiment = {
                0: "Negative 😞",
                2: "Neutral 😐",
                4: "Positive 😊"
            }

            st.success(
                "Predicted Sentiment: "
                + sentiment[prediction]
            )

            probabilities = model.predict_proba(
                tweet_vector
            )[0]

            result = pd.DataFrame({
                "Sentiment": [
                    sentiment[int(x)]
                    for x in model.classes_
                ],
                "Probability": probabilities
            })

            st.bar_chart(
                result.set_index("Sentiment")
            )

    else:

        st.warning("Please enter a tweet!")


elif page == "Data Cleaning & Download":

    
    st.header("🧹 Data Cleaning")

    if st.button("Clean Dataset"):

        cleaned_df = clean_dataset(df)

        st.success("Data Cleaned Successfully!")

        st.dataframe(cleaned_df)

        csv = cleaned_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Cleaned Dataset",
            csv,
            "cleaned_twitter_data.csv",
            "text/csv"
        )


# --------------------------------
# MODEL PERFORMANCE
# --------------------------------

elif page == "Model Performance":

    st.header("📈 Machine Learning Performance")

    with st.spinner("Training Model..."):

        vectorizer, model, y_test, predictions, accuracy = train_model(
        df["clean_text"].tolist(),
        df["sentiment"].tolist()
        )

        st.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
        )

        st.subheader("Confusion Matrix")

        labels = sorted(df["sentiment"].unique())

        cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
        )

        names = {
        0: "Negative",
        2: "Neutral",
        4: "Positive"
        }

        fig, ax = plt.subplots(figsize=(7, 5))

        sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[names[int(x)] for x in labels],
        yticklabels=[names[int(x)] for x in labels],
        ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Classification Report")

        report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=[names[int(x)] for x in labels],
        output_dict=True,
        zero_division=0
        )

        st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
        )

# --------------------------------
# FOOTER
# --------------------------------

    st.divider()

    st.caption(
        "Twitter Sentiment Analysis | Python | Streamlit | Machine Learning"
    )
