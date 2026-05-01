import torch
import requests
import streamlit as st
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

from config import *
from src.db_logger import log_prediction
from src.inference import predict_sentiment
from src.data_processing import clean_text


def fetch_reddit_posts(subreddit_name: str, limit: int = 10):
    url = f"https://www.reddit.com/r/{subreddit_name}/hot.json?limit={limit}"
    headers = {"User-Agent": "sentiment-bot/0.1"}
    response = requests.get(url, headers=headers)
    data = response.json()
    posts, titles = [], []
    for post in data["data"]["children"]:
        p = post["data"]
        text = clean_text((p["title"] + " " + p.get("selftext", "")).strip())
        if text:
            posts.append(text)
            titles.append(p["title"])
    return posts, titles


def run_sentiment(texts, model_path, n_classes, model_choice):
    device = torch.device(DEVICE)
    predictions, confidences = predict_sentiment(
        text=texts, path_to_model=model_path, device=device, n_classes=n_classes
    )
    sentiment_labels = (
        SENTIMENT_MAPPING_3_LABEL_VERSION if model_choice == "3-class model" else SENTIMENT_MAPPING
    )
    return predictions, confidences, sentiment_labels


def display_results(texts, predictions, confidences, sentiment_labels, titles=None, source="Streamlit App", n_classes=3):
    st.subheader("Results:")
    for idx, (text, pred, conf) in enumerate(zip(texts, predictions, confidences)):
        sentiment = sentiment_labels.get(pred, "Unknown sentiment")
        color = COLOR_MAPPING.get(sentiment, "black")
        log_prediction(text, pred, conf, source, n_classes)
        display_title = titles[idx] if titles else text
        st.markdown(f"**Post {idx + 1}:** {display_title[:120]}")
        st.markdown(
            f"<span style='color:{color}; font-weight:bold;'>Predicted Sentiment: {sentiment} ({conf:.2f}% confidence)</span>",
            unsafe_allow_html=True,
        )
        st.markdown("---")


def main():
    st.set_page_config(page_title=APP_NAME, layout="centered")
    st.markdown("<h1>💬 Sentiment Analysis App</h1>", unsafe_allow_html=True)

    st.sidebar.header("⚙️ Settings")
    model_choice = st.sidebar.radio("Select Sentiment Model:", options=["3-class model", "5-class model"], index=0)
    n_classes = 3 if model_choice == "3-class model" else 5
    model_path = PRETRAINED_MODEL_3_CLASS_PATH if model_choice == "3-class model" else PRETRAINED_MODEL_5_CLASS_PATH

    # Tabs for Text vs Reddit
    tab1, tab2 = st.tabs(["✏️ Text Input", "🤖 Reddit Posts"])

    # --- Tab 1: Manual Text ---
    with tab1:
        user_input = st.text_area("Enter text for sentiment analysis (use '||' to separate multiple):", "")
        if st.button("🔍 Analyze Sentiment"):
            if user_input:
                texts = [t.strip() for t in user_input.split("||") if t.strip()]
                try:
                    predictions, confidences, sentiment_labels = run_sentiment(texts, model_path, n_classes, model_choice)
                    display_results(texts, predictions, confidences, sentiment_labels, n_classes=n_classes)
                except Exception as e:
                    st.error(f"❌ Error: {e}")
            else:
                st.warning("⚠️ Please enter some text!")

    # --- Tab 2: Reddit ---
    with tab2:
        subreddit = st.text_input("Enter subreddit name (e.g. technology, worldnews):", "")
        limit = st.slider("Number of posts to fetch:", min_value=1, max_value=25, value=10)
        if st.button("🚀 Fetch & Analyze Reddit Posts"):
            if subreddit:
                with st.spinner(f"Fetching posts from r/{subreddit}..."):
                    try:
                        texts, titles = fetch_reddit_posts(subreddit, limit)
                        st.success(f"✅ Fetched {len(texts)} posts from r/{subreddit}")
                        predictions, confidences, sentiment_labels = run_sentiment(texts, model_path, n_classes, model_choice)
                        display_results(texts, predictions, confidences, sentiment_labels, titles=titles, source="Streamlit Reddit", n_classes=n_classes)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")
            else:
                st.warning("⚠️ Please enter a subreddit name!")


if __name__ == "__main__":
    main()