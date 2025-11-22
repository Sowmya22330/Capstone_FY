from dotenv import load_dotenv
import os
from datetime import datetime
from twitter_backend import *

load_dotenv()

# --- Initialize clients ---
BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN")
API_KEY = os.getenv("TWITTER_API_KEY")
API_SECRET = os.getenv("TWITTER_API_SECRET")
ACCESS_TOKEN = os.getenv("TWITTER_ACCESS_TOKEN")
ACCESS_SECRET = os.getenv("TWITTER_ACCESS_SECRET")

v2_client = init_v2_client(BEARER_TOKEN)
v1_client = init_v1_client(API_KEY, API_SECRET, ACCESS_TOKEN, ACCESS_SECRET)

# --- Load counter ---
counter = load_counter()
print(f"Monthly usage: {counter['tweets_fetched']} / 1500 tweets")

if counter["tweets_fetched"] >= 1500:
    print("⚠️ You have reached the monthly free-tier limit. Wait until next month.")
    exit()

# --- Show trending topics ---
try:
    trends = get_global_trends(v1_client)
    print("\n🔥 Top 10 Global Trending Hashtags:")
    for i, t in enumerate(trends,1):
        print(f"{i}. {t}")
except Exception as e:
    print("⚠️ Could not fetch trends:", e)
    trends = []

choice = input("\nEnter a hashtag/keyword (or trending topic number): ").strip()
if choice.isdigit() and 1 <= int(choice) <= len(trends):
    query = trends[int(choice)-1]
else:
    query = choice

# --- Safe run limit ---
remaining_quota = 1500 - counter["tweets_fetched"]
run_limit = min(PER_RUN_LIMIT, remaining_quota)

# --- Fetch tweets ---
df = fetch_tweets(v2_client, query=query, max_tweets=run_limit)
if df.empty:
    print("No tweets found. Try again later.")
    exit()

# --- Save and summarize ---
save_tweets(df)
print_summary(df)

# --- Hashtags / keywords ---
top_hashtags, top_keywords = get_trending_topics(df)
print("\nTop hashtags:", top_hashtags)
print("Top keywords:", top_keywords)

# --- Sentiment analysis ---
df, recommendation = analyze_sentiment(df)
print("\nRecommendation:", recommendation)

# --- Engagement Matrix ---
df, model = engagement_matrix(df)

# --- Visualizations ---
plot_engagement(df, query)
plot_wordcloud(df)
plot_time_series(df, query)

# --- Update counter ---
counter["tweets_fetched"] += len(df)
counter["month"] = datetime.now().month
save_counter(counter)
