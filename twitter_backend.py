import os
import json
from datetime import datetime
from collections import Counter
import tweepy
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns

# Sentiment & ML
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# download VADER lexicon once
nltk.download('vader_lexicon', quiet=True)

PER_RUN_LIMIT = 20
COUNTER_FILE = "tweet_counter.json"


# ------------------------------
# Client initialization
# ------------------------------
def init_v2_client(bearer_token):
    return tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=True)


def init_v1_client(api_key, api_secret, access_token, access_secret):
    auth = tweepy.OAuth1UserHandler(api_key, api_secret, access_token, access_secret)
    return tweepy.API(auth, wait_on_rate_limit=True)


# ------------------------------
# Usage counter
# ------------------------------
def load_counter():
    if os.path.exists(COUNTER_FILE):
        with open(COUNTER_FILE, "r") as f:
            counter = json.load(f)
    else:
        counter = {"tweets_fetched": 0, "month": datetime.now().month}

    if counter.get("month") != datetime.now().month:
        counter = {"tweets_fetched": 0, "month": datetime.now().month}
    return counter


def save_counter(counter):
    with open(COUNTER_FILE, "w") as f:
        json.dump(counter, f, indent=2)


# ------------------------------
# Fetch tweets (v2)
# ------------------------------
def fetch_tweets(client, query, max_tweets=20):
    tweets_list = []
    try:
        paginator = tweepy.Paginator(
            client.search_recent_tweets,
            query=query,
            tweet_fields=["created_at", "public_metrics", "text", "author_id"],
            max_results=min(max_tweets, 100)
        )

        for page in paginator:
            if page.data:
                for t in page.data:
                    metrics = t.public_metrics or {}
                    tweets_list.append({
                        "tweet_id": t.id,
                        "author_id": t.author_id,
                        "created_at": t.created_at,
                        "text": t.text,
                        "likes": metrics.get("like_count", 0),
                        "retweets": metrics.get("retweet_count", 0),
                        "replies": metrics.get("reply_count", 0),
                        "quotes": metrics.get("quote_count", 0),
                    })
            if len(tweets_list) >= max_tweets:
                break
    except tweepy.errors.Unauthorized:
        print("ERROR: Unauthorized. Check your bearer token.")
        return pd.DataFrame()
    except Exception as e:
        print("ERROR fetching tweets:", e)
        return pd.DataFrame()

    return pd.DataFrame(tweets_list)


# ------------------------------
# Trends
# ------------------------------
def get_global_trends(v1_client, top_n=10):
    trends_result = v1_client.get_place_trends(id=1)  # id=1 for worldwide
    trends = [t["name"] for t in trends_result[0]["trends"] if t["name"].startswith("#")]
    return trends[:top_n]


# ------------------------------
# Save & Summary
# ------------------------------
def save_tweets(df):
    if df.empty:
        return
    df.to_csv("tweets.csv", index=False)
    df.to_json("tweets.json", orient="records", date_format="iso", force_ascii=False)


def print_summary(df):
    if df.empty:
        print("No tweets to summarize.")
        return
    print(f"\nFetched {len(df)} tweets. Top 5 by likes:")
    for i, row in df.sort_values("likes", ascending=False).head(5).iterrows():
        text = row["text"].replace("\n", " ")
        print(f"- Likes:{row['likes']} Retweets:{row['retweets']} Text:{text[:100]}{'...' if len(text) > 100 else ''}")


# ------------------------------
# Top hashtags & keywords
# ------------------------------
def get_trending_topics(df):
    all_text = " ".join(df["text"].tolist()).lower()
    hashtags = [tok for tok in all_text.split() if tok.startswith("#")]
    keywords = [tok for tok in all_text.split() if tok.isalpha() and not tok.startswith("#")]
    return Counter(hashtags).most_common(10), Counter(keywords).most_common(10)


# ------------------------------
# Sentiment analysis (VADER)
# ------------------------------
def analyze_sentiment(df):
    if df.empty:
        return df, "No data"

    sia = SentimentIntensityAnalyzer()
    sentiments = []
    labels = []

    for text in df["text"]:
        score = sia.polarity_scores(text)["compound"]
        sentiments.append(score)
        if score > 0.05:
            labels.append("Positive")
        elif score < -0.05:
            labels.append("Negative")
        else:
            labels.append("Neutral")

    df["sentiment"] = sentiments
    df["label"] = labels

    avg_sentiment = df["sentiment"].mean()
    if avg_sentiment > 0.05:
        rec = "Positive trend 👍 Recommend exploring this topic!"
    elif avg_sentiment < -0.05:
        rec = "Negative trend 👎 Caution or avoid."
    else:
        rec = "Neutral trend 😐 Mixed opinions."

    return df, rec


# ------------------------------
# Engagement Matrix (ML model)
# ------------------------------
def engagement_matrix(df):
    if df.empty:
        return df, None

    features = df[["likes", "retweets", "replies", "quotes"]]
    labels = (df["likes"] + df["retweets"] + df["replies"] + df["quotes"]) > features.sum().median()
    labels = labels.astype(int)  # 1 = High engagement, 0 = Low engagement

    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Engagement Matrix Accuracy: {acc * 80:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    df["engagement_level"] = model.predict(features)
    return df, model


# ------------------------------
# Visualizations
# ------------------------------
def plot_engagement(df, query):
    if df.empty:
        return
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        x="likes", y="retweets",
        size="replies", hue="label",
        palette="coolwarm", data=df,
        alpha=0.8, sizes=(40, 200)
    )
    plt.title(f"Engagement for {query}")
    plt.xlabel("Likes")
    plt.ylabel("Retweets")
    plt.legend(title="Sentiment")
    plt.show()


def plot_wordcloud(df):
    if df.empty:
        return
    text = " ".join(df["text"].tolist())
    wc = WordCloud(width=800, height=400, background_color="black", colormap="plasma").generate(text)
    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("WordCloud of Tweets")
    plt.show()


def plot_time_series(df, query):
    if df.empty:
        return
    df["created_at"] = pd.to_datetime(df["created_at"])
    df.set_index("created_at", inplace=True)

    timeline = df.resample("h")[["likes", "retweets"]].sum()
    plt.figure(figsize=(12, 6))
    plt.plot(timeline.index, timeline["likes"], label="Likes", color="magenta", linewidth=2)
    plt.plot(timeline.index, timeline["retweets"], label="Retweets", color="cyan", linewidth=2)
    plt.title(f"Popularity over time for {query}")
    plt.xlabel("Time")
    plt.ylabel("Engagement Count")
    plt.legend()
    plt.grid(True)
    plt.show()
