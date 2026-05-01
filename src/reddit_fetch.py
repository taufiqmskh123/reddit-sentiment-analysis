import praw
from src.data_processing import clean_text

def fetch_reddit_posts(subreddit_name: str, limit: int = 50):
    reddit = praw.Reddit(
        client_id="YOUR_CLIENT_ID",
        client_secret="YOUR_CLIENT_SECRET",
        user_agent="sentiment-bot"
    )
    posts = []
    for post in reddit.subreddit(subreddit_name).hot(limit=limit):
        text = (post.title + " " + post.selftext).strip()
        posts.append({
            "id": post.id,
            "title": post.title,
            "text": clean_text(text)   # reuse existing cleaner
        })
    return posts