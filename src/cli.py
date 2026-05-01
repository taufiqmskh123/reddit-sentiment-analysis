import argparse
import requests

from config import *
from src.db_logger import log_prediction
from src.inference import predict_sentiment
from src.data_processing import clean_text


def get_texts_from_reddit(subreddit_name: str, limit: int = 20):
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


def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis CLI")
    parser.add_argument("text", type=str, nargs="?", help="Input text. Use '||' to separate multiple texts.")
    parser.add_argument("--model", type=str, required=True, help="Model to use: '3-class' or '5-class'")
    parser.add_argument("--reddit", type=str, default=None, help="Subreddit name to fetch posts from")
    parser.add_argument("--limit", type=int, default=20, help="Number of Reddit posts (default: 20)")
    args = parser.parse_args()

    titles = None
    if args.reddit:
        sample_texts, titles = get_texts_from_reddit(args.reddit, args.limit)
        print(f"\n✅ Fetched {len(sample_texts)} posts from r/{args.reddit}\n")
    elif args.text:
        if not args.text.strip():
            raise ValueError("Input text cannot be empty.")
        sample_texts = [t.strip() for t in args.text.split("||") if t.strip()]
    else:
        raise ValueError("Provide either text input or --reddit <subreddit>")

    if args.model not in ["3-class", "5-class"]:
        print("❌ Error: Invalid model choice. Use '3-class' or '5-class'.")
        raise ValueError("Invalid model choice")

    if args.model == "3-class":
        model_path = PRETRAINED_MODEL_3_CLASS_PATH
        sentiment_labels = SENTIMENT_MAPPING_3_LABEL_VERSION
        n_classes = 3
    else:
        model_path = PRETRAINED_MODEL_5_CLASS_PATH
        sentiment_labels = SENTIMENT_MAPPING
        n_classes = 5

    try:
        predictions, confidences = predict_sentiment(
            text=sample_texts,
            path_to_model=model_path,
            n_classes=n_classes,
            device=DEVICE,
        )
    except Exception as e:
        print(f"❌ Error during sentiment analysis: {e}")
        return

    print("\nSentiment Analysis Results:\n")
    for idx, (text, pred, conf) in enumerate(zip(sample_texts, predictions, confidences)):
        sentiment = sentiment_labels.get(pred, "Unknown")
        display_title = titles[idx] if titles else text
        print(f"{'-' * 45}")
        print(f"Post {idx + 1}: {display_title[:80]}")
        print(f"Predicted Sentiment: {sentiment} ({conf:.2f}%)\n")
        log_prediction(text, pred, conf, "CLI", n_classes)


if __name__ == "__main__":
    main()