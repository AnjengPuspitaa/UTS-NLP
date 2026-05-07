from flask import Flask, render_template, request
import pandas as pd
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation

# Download NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

app = Flask(__name__)

# LOAD DATASET
df = pd.read_csv("dataset/final_cleaned_reviews.csv")
df = df.dropna(subset=['final_review', 'review']).reset_index(drop=True)
df['final_review'] = df['final_review'].astype(str)
df['review'] = df['review'].astype(str)

# NLP SETUP
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

# PREPROCESSING
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def preprocess_text(text):
    tokens = word_tokenize(text)
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

def stem_text(text):
    tokens = word_tokenize(text)
    stemmed_tokens = [stemmer.stem(word) for word in tokens if word.strip() != ""]
    return " ".join(stemmed_tokens)

# TOPIC LABEL
def interpret_topic(top_words):
    topic_text = " ".join(top_words)

    if any(word in topic_text for word in ["login", "password", "fingerprint", "account"]):
        return "Authentication & Login Issues"
    elif any(word in topic_text for word in ["updat", "bug", "crash", "error"]):
        return "App Update, Crash & Error Issues"
    elif any(word in topic_text for word in ["ad", "advertis"]):
        return "Ads & User Experience"
    elif any(word in topic_text for word in ["news", "notif"]):
        return "News & Notification Features"
    elif any(word in topic_text for word in ["health", "food", "sport", "workout"]):
        return "Health & Lifestyle Apps"
    else:
        return "General User Experience"

# TF-IDF
vectorizer = TfidfVectorizer(max_features=500)
tfidf_matrix = vectorizer.fit_transform(df['final_review'])

# ROUTES
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/search", methods=["POST"])
def search():
    query = request.form["query"]

    # PREPROCESSING

    cleaned_query = clean_text(query)
    processed_query = preprocess_text(cleaned_query)
    final_query = stem_text(processed_query)

    # TF-IDF
    query_vector = vectorizer.transform([final_query])

    # Cosine similarity
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix)

    # TOP 5 TOPIK RELEVAN
    top_indices = similarity_scores.argsort()[0][-5:][::-1]

    results = [
        {
            "text": df.iloc[idx]['review'],
            "score": round(similarity_scores[0][idx], 4)
        }
        for idx in top_indices
    ]

    # LDA Berdasarkan Topik Relevan
    top_reviews = df.iloc[top_indices]['final_review']

    local_vectorizer = TfidfVectorizer(max_features=50)
    local_tfidf = local_vectorizer.fit_transform(top_reviews)

    lda = LatentDirichletAllocation(n_components=2, random_state=42)
    lda.fit(local_tfidf)

    local_feature_names = local_vectorizer.get_feature_names_out()

    topics = []

    for topic in lda.components_:
        top_words = [local_feature_names[i] for i in topic.argsort()[-5:]]
        topic_label = interpret_topic(top_words)

        topics.append({
            "label": topic_label,
            "keywords": ", ".join(top_words)
        })

    return render_template(
        "result.html",
        query=query,
        results=results,
        topics=topics
    )

# RUN APP
if __name__ == "__main__":
    app.run(debug=True)