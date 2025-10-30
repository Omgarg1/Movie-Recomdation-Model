# =============================================
# MOVIE RECOMMENDATION SYSTEM (CONTENT-BASED)
# WITH PICKLE STORAGE
# =============================================

import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ====================================================
# 1. LOAD DATA
# ====================================================
def load_data(csv_path: str):
    """
    Load movies dataset.
    Must have: title, genres, keywords, cast, director (optional)
    """
    movies = pd.read_csv(csv_path)
    if 'title' not in movies.columns:
        raise ValueError("❌ Dataset must contain a 'title' column.")
    return movies


# ====================================================
# 2. PREPROCESS DATA
# ====================================================
def preprocess_movies(movies: pd.DataFrame) -> pd.DataFrame:
    """
    Combine textual features into one column ('soup') for vectorization.
    """
    for col in ['genres', 'keywords', 'cast', 'director']:
        if col not in movies.columns:
            movies[col] = ''
        else:
            movies[col] = movies[col].fillna('').astype(str)

    # Combine all text features
    movies['soup'] = (
        movies['genres'] + ' ' +
        movies['keywords'] + ' ' +
        movies['cast'] + ' ' +
        movies['director']
    )
    return movies


# ====================================================
# 3. BUILD TF-IDF MODEL
# ====================================================
def build_content_model(movies: pd.DataFrame):
    """
    Build TF-IDF model and cosine similarity matrix.
    """
    print("🔧 Building TF-IDF model...")
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['soup'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    print("✅ Model built successfully!")
    return tfidf, cosine_sim


# ====================================================
# 4. RECOMMENDATION FUNCTION
# ====================================================
def get_recommendations(title: str, movies: pd.DataFrame, cosine_sim):
    """
    Recommend top 10 similar movies for a given title.
    """
    indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

    if title not in indices:
        return f"❌ Movie '{title}' not found in dataset."

    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return movies['title'].iloc[movie_indices].tolist()


# ====================================================
# 5. SAVE / LOAD MODELS WITH PICKLE
# ====================================================
def save_pickle(obj, filename: str):
    with open(filename, 'wb') as file:
        pickle.dump(obj, file)
    print(f"💾 Saved to '{filename}'.")


def load_pickle(filename: str):
    with open(filename, 'rb') as file:
        return pickle.load(file)


# ====================================================
# 6. SAVE / LOAD MOVIE NAMES
# ====================================================
def save_movie_names(movies, filename: str):
    """
    Save all movie titles to pickle file.
    """
    names = movies['title'].tolist()
    save_pickle(names, filename)


def load_movie_names(filename: str):
    """
    Load movie names list from pickle file.
    """
    names = load_pickle(filename)
    return names


# ====================================================
# 7. SEARCH / AUTOCOMPLETE FUNCTION
# ====================================================
def search_movie(query: str, movie_names):
    """
    Find movies that contain the search query (case-insensitive).
    """
    query = query.strip().lower()
    matches = [name for name in movie_names if query in name.lower()]
    return matches[:10]  # show only first 10 matches


# ====================================================
# 8. MAIN DRIVER
# ====================================================
if __name__ == "__main__":
    print("🎬 Loading dataset...")
    movies = load_data("Movie_Dataset.csv")

    print("🧹 Preprocessing data...")
    movies = preprocess_movies(movies)

    print("⚙️ Building content-based model...")
    tfidf, cosine_sim = build_content_model(movies)

    # Save models & names
    save_pickle(tfidf, "tfidf_vectorizer.pkl")
    save_pickle(cosine_sim, "cosine_similarity.pkl")
    save_movie_names(movies, "movie_names.pkl")

    # Load them back (just to confirm)
    cosine_sim = load_pickle("cosine_similarity.pkl")
    movie_names = load_movie_names("movie_names.pkl")

    print("\n✅ All models and data saved successfully!")

    # Interactive recommendation
    while True:
        query = input("\n🔎 Enter movie name (or 'exit' to quit): ").strip()
        if query.lower() == 'exit':
            print("👋 Exiting recommendation system.")
            break

        matches = search_movie(query, movie_names)
        if not matches:
            print("❌ No movies found with that name.")
            continue

        print("\n🎥 Matching movies:")
        for i, m in enumerate(matches, start=1):
            print(f"{i}. {m}")

        choice = input("\nEnter exact movie name for recommendations: ").strip()
        if choice not in movie_names:
            print("❌ Please enter a valid full movie name from the list.")
            continue

        recs = get_recommendations(choice, movies, cosine_sim)
        print(f"\n🎯 Movies similar to '{choice}':")
        for i, r in enumerate(recs, start=1):
            print(f"{i}. {r}")
