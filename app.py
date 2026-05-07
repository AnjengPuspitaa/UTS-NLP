import pandas as pd
import re
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation

nltk.download('punkt')
nltk.download('stopwords')
stemmer = PorterStemmer()

#Load Dataset
df = pd.read_csv("dataset/googleplaystore_user_reviews.csv")
df = df[['Translated_Review']]
df = df.dropna()
df.columns = ['review']
df = df.reset_index(drop=True)
df = df.head(2000)

print("===== SAMPLE DATA REVIEW =====")
print(df.head())

print("\nTotal jumlah review:", df.shape)

#Preprocessing
def clean_text(text):
    text = text.lower()  
    text = re.sub(r'[^a-zA-Z\s]', '', text) 
    return text

df['cleaned_review'] = df['review'].apply(clean_text)

print("\n===== SEBELUM vs SESUDAH CLEANING =====")
for i in range(5):
    print(f"\nOriginal : {df['review'][i]}")
    print(f"Cleaned  : {df['cleaned_review'][i]}")

stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    tokens = word_tokenize(text)  # pecah jadi kata
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return " ".join(filtered_tokens)

df['processed_review'] = df['cleaned_review'].apply(preprocess_text)

print("\n===== TOKENIZATION + STOPWORD REMOVAL =====")
for i in range(5):
    print(f"\nCleaned   : {df['cleaned_review'][i]}")
    print(f"Processed : {df['processed_review'][i]}")

def stem_text(text):
    tokens = word_tokenize(text)
    stemmed_tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(stemmed_tokens)

df['final_review'] = df['processed_review'].apply(stem_text)

print("\n===== HASIL STEMMING =====")
for i in range(5):
    print(f"\nProcessed : {df['processed_review'][i]}")
    print(f"Final     : {df['final_review'][i]}")

#TF-IDF
vectorizer = TfidfVectorizer(max_features=500)

tfidf_matrix = vectorizer.fit_transform(df['final_review'])

print("\n===== TF-IDF MATRIX =====")
print("Shape:", tfidf_matrix.shape)

print("\nSample Features:")
print(vectorizer.get_feature_names_out()[:20])

#information retrieval
query = "app crash login problem"

cleaned_query = clean_text(query)
processed_query = preprocess_text(cleaned_query)
final_query = stem_text(processed_query)

query_vector = vectorizer.transform([final_query])

similarity_scores = cosine_similarity(query_vector, tfidf_matrix)

top_indices = similarity_scores.argsort()[0][-5:][::-1]

print("\n===== REVIEW PALING RELEVAN =====")
for idx in top_indices:
    print(f"\nScore: {similarity_scores[0][idx]:.4f}")
    print("Review:", df.iloc[idx]['review'])

#Topic Modeling (LDA)
lda = LatentDirichletAllocation(n_components=5, random_state=42)

lda.fit(tfidf_matrix)
print("\n===== LDA =====")

feature_names = vectorizer.get_feature_names_out()

for topic_idx, topic in enumerate(lda.components_):
    top_keywords = [feature_names[i] for i in topic.argsort()[-10:]]
    print(f"\nTopik {topic_idx + 1}:")
    print(", ".join(top_keywords))

# Simpan hasil preprocessing final
df.to_csv("dataset/final_cleaned_reviews.csv", index=False)

print("\nFile berhasil disimpan: final_cleaned_reviews.csv")


