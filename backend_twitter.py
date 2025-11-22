import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from googletrans import Translator
from wordcloud import WordCloud
import matplotlib

# ---- Global Variables ----
BEARER_TOKEN = "AAAAAAAAAAAAAAAAAAAAAE%2FU4AEAAAAAH4bqhIivBriw8GqIAjBqMahlO1Q%3D3AstQdoztLOmRuTZPovRphaKJAxYv4MVTz8fQ7RT8abuW6wLpQ"   # <-- replace with your real token
SEARCH_URL = "https://api.twitter.com/2/tweets/search/recent"
MAX_RESULTS = 50   # max 100 in free tier

# Set font to handle Telugu (after installing Noto Sans Telugu on your system)
matplotlib.rcParams['font.family'] = 'Noto Sans Telugu'


# ---- Step 1: Fetch Tweets ----
def fetch_tweets(query, max_results=50):
    headers = {"Authorization": f"Bearer {BEARER_TOKEN}"}
    params = {
        "query": query,
        "max_results": min(max_results, 100),
        "tweet.fields": "id,text,author_id,created_at,public_metrics"
    }

    response = requests.get(SEARCH_URL, headers=headers, params=params)
    if response.status_code != 200:
        raise Exception(f"Error fetching tweets: {response.text}")

    data = response.json()
    tweets = []
    for item in data.get("data", []):
        metrics = item["public_metrics"]
        tweets.append({
            "tweet_id": item["id"],
            "text": item["text"],
            "author_id": item["author_id"],
            "created_at": item["created_at"],
            "retweet_count": metrics.get("retweet_count", 0),
            "reply_count": metrics.get("reply_count", 0),
            "like_count": metrics.get("like_count", 0),
            "quote_count": metrics.get("quote_count", 0)
        })
    return pd.DataFrame(tweets)


# ---- Step 2: Sentiment Analysis ----
def add_sentiment(df):
    analyzer = SentimentIntensityAnalyzer()
    translator = Translator()

    sentiments = []
    for text in df['text']:
        try:
            # Translate non-English tweets into English for VADER
            translated = translator.translate(str(text), dest='en').text
        except Exception:
            translated = str(text)

        score = analyzer.polarity_scores(translated)
        if score['compound'] >= 0.05:
            sentiments.append("Positive")
        elif score['compound'] <= -0.05:
            sentiments.append("Negative")
        else:
            sentiments.append("Neutral")

    df['sentiment'] = sentiments
    return df


# ---- Step 3: Prepare Data ----
def prepare_data(df):
    df['created_at'] = pd.to_datetime(df['created_at'])
    df['hour'] = df['created_at'].dt.hour
    df['day'] = df['created_at'].dt.dayofweek

    df['engagement'] = df['like_count'] + df['retweet_count'] + df['reply_count'] + df['quote_count']
    median_engagement = df['engagement'].median()
    df['isPopular'] = (df['engagement'] > median_engagement).astype(int)

    features = df[['like_count', 'retweet_count', 'reply_count', 'quote_count', 'hour', 'day']]
    target = df['isPopular']

    return features, target, df


# ---- Step 4: Train Random Forest ----
def train_random_forest(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n=== Model Evaluation ===")
    print(classification_report(y_test, y_pred))
    print("Accuracy Score:", acc)

    return clf, acc


# ---- Step 5: Visualizations ----
def plot_sentiment_distribution(df):
    sns.countplot(x='sentiment', data=df, order=['Positive', 'Negative', 'Neutral'])
    plt.title("Sentiment Distribution")
    plt.show()


def plot_engagement(df):
    top_df = df.sort_values(by="engagement", ascending=False).head(10)
    sns.barplot(x="text", y="engagement", data=top_df)
    plt.xticks(rotation=90)
    plt.title("Top 10 Tweets by Engagement")
    plt.show()


def plot_wordcloud(df, sentiment_label):
    text = " ".join(df[df['sentiment'] == sentiment_label]['text'].astype(str))
    if not text.strip():
        print(f"No {sentiment_label} tweets available for word cloud.")
        return

    wc = WordCloud(width=800, height=400, background_color="white").generate(text)

    plt.figure(figsize=(10, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(f"Word Cloud - {sentiment_label} Tweets", fontsize=16)
    plt.show()


def plot_sentiment_heatmap(df):
    pivot = df.pivot_table(values='tweet_id',
                           index='hour',
                           columns='sentiment',
                           aggfunc='count',
                           fill_value=0)

    sns.heatmap(pivot, cmap="YlGnBu", annot=True, fmt="d")
    plt.title("Sentiment Heatmap (Hour vs Sentiment)")
    plt.xlabel("Sentiment")
    plt.ylabel("Hour of Day")
    plt.show()


def plot_day_sentiment_heatmap(df):
    pivot = df.pivot_table(values='tweet_id',
                           index='day',
                           columns='sentiment',
                           aggfunc='count',
                           fill_value=0)

    sns.heatmap(pivot, cmap="YlOrBr", annot=True, fmt="d")
    plt.title("Sentiment Heatmap (Day vs Sentiment)")
    plt.xlabel("Sentiment")
    plt.ylabel("Day of Week (0=Mon)")
    plt.show()
