import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================
# 🌐 TMDB API Setup
# ============================
TMDB_API_KEY = "dfbe7f6a3608fc9807a0cbbaac2ae514"
TMDB_BASE_URL = "https://api.themoviedb.org/3"

# ----------------------------
# 🎞️ Fetch Poster & Details
# ----------------------------
def fetch_movie_details(movie_title):
    """Fetch movie details including poster, rating, overview, and TMDB link."""
    try:
        url = f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={movie_title}"
        response = requests.get(url)
        data = response.json()

        if data['results']:
            movie = data['results'][0]
            poster_path = movie.get('poster_path')
            rating = movie.get('vote_average', 'N/A')
            overview = movie.get('overview', 'No description available.')
            movie_id = movie.get('id')
            full_path = f"https://image.tmdb.org/t/p/w500/{poster_path}" if poster_path else "https://via.placeholder.com/500x750?text=No+Poster"
            tmdb_link = f"https://www.themoviedb.org/movie/{movie_id}" if movie_id else "#"
            return full_path, rating, overview, tmdb_link
        else:
            return "https://via.placeholder.com/500x750?text=Poster+Not+Available", "N/A", "No description available.", "#"
    except:
        return "https://via.placeholder.com/500x750?text=Poster+Error", "N/A", "Error fetching details.", "#"

# ----------------------------
# 🌟 Fetch Trending Movies
# ----------------------------
def fetch_trending_movies():
    """Fetch top trending movies of today from TMDB."""
    try:
        url = f"{TMDB_BASE_URL}/trending/movie/day?api_key={TMDB_API_KEY}"
        response = requests.get(url)
        data = response.json()
        trending = []

        for movie in data['results'][:10]:  # top 10 movies
            poster_path = movie.get('poster_path')
            full_path = f"https://image.tmdb.org/t/p/w200/{poster_path}" if poster_path else "https://via.placeholder.com/200x300?text=No+Poster"
            tmdb_link = f"https://www.themoviedb.org/movie/{movie['id']}"
            trending.append({
                'title': movie['title'],
                'poster': full_path,
                'link': tmdb_link
            })
        return trending
    except:
        return []

# ============================
# 🎬 Load Dataset
# ============================
try:
    movies = pd.read_csv("Movie_Dataset.csv")
except FileNotFoundError:
    st.error("❌ 'Movie_Dataset.csv' not found. Please ensure it's in the same folder.")
    st.stop()

required_cols = ['title', 'genres', 'overview']
for col in required_cols:
    if col not in movies.columns:
        st.error(f"❌ Missing required column: '{col}' in dataset!")
        st.stop()

# ============================
# 🧠 Feature Engineering
# ============================
def clean_text(x):
    if isinstance(x, str):
        return x.lower().replace(" ", "")
    else:
        return ""

movies['tags'] = movies['overview'].fillna('') + " " + movies['genres'].fillna('')
movies['tags'] = movies['tags'].apply(clean_text)

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()
similarity = cosine_similarity(vectors)

# ============================
# 🎥 Recommend Function
# ============================
def recommend(movie):
    if movie not in movies['title'].values:
        st.warning("⚠️ Movie not found in dataset!")
        return [], [], [], [], []

    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    recommended_movies, posters, ratings, overviews, links = [], [], [], [], []

    for i in movie_list:
        title = movies.iloc[i[0]].title
        poster, rating, overview, link = fetch_movie_details(title)
        recommended_movies.append(title)
        posters.append(poster)
        ratings.append(rating)
        overviews.append(overview)
        links.append(link)

    return recommended_movies, posters, ratings, overviews, links

# ============================
# 🎨 Streamlit UI
# ============================
st.set_page_config(page_title="🎬 Movie Recommender", layout="wide")

st.markdown("""
    <style>
        body {
            background-color: #121212;
            color: #f5f5f5;
        }
        .main {
            background-color: #1c1c1c;
            color: #ffffff;
        }
        h1, h2, h3 {
            text-align: center;
            color: #f0f0f0;
            font-family: 'Trebuchet MS', sans-serif;
        }
        .stSelectbox label {
            font-size: 18px !important;
            color: #f5f5f5 !important;
        }
        .movie-card {
            background-color: #222;
            padding: 12px;
            border-radius: 12px;
            text-align: center;
            box-shadow: 0 4px 10px rgba(0,0,0,0.4);
        }
        .movie-title {
            font-size: 16px;
            font-weight: bold;
            color: #ffffff;
            margin-top: 10px;
        }
        .movie-rating {
            color: #FFD700;
            font-weight: bold;
        }
        .movie-desc {
            font-size: 13px;
            color: #cccccc;
            text-align: justify;
            margin-top: 6px;
        }
        .movie-card a {
            text-decoration: none;
        }
        .stButton>button {
            background-color: #E50914;
            color: white;
            font-size: 16px;
            border-radius: 8px;
            height: 3em;
            width: 100%;
            border: none;
        }
        .stButton>button:hover {
            background-color: #b20710;
            transition: 0.3s;
        }
    </style>
""", unsafe_allow_html=True)

# ============================
# 🏠 Main Layout
# ============================
st.title("🍿 Movie Recommendation System")

# Sidebar: Trending Movies
st.sidebar.header("🔥 Top Trending Movies Today")
trending_movies = fetch_trending_movies()

if trending_movies:
    for movie in trending_movies:
        st.sidebar.markdown(f"""
            <a href="{movie['link']}" target="_blank">
                <img src="{movie['poster']}" width="100%"><br>
                <b style='color:#fff;'>{movie['title']}</b>
            </a>
            <hr style='margin:6px 0;'>
        """, unsafe_allow_html=True)
else:
    st.sidebar.warning("No trending data available.")

# Main Recommendation System
selected_movie_name = st.selectbox(
    "🎥 Select a movie to get personalized recommendations:",
    movies['title'].values
)

if st.button("🎞 Recommend"):
    st.subheader("✨ Top 5 Recommended Movies For You ✨")

    names, posters, ratings, overviews, links = recommend(selected_movie_name)

    if names:
        cols = st.columns(5)
        for idx, col in enumerate(cols):
            with col:
                st.markdown(f"""
                    <div class="movie-card">
                        <a href="{links[idx]}" target="_blank">
                            <img src="{posters[idx]}" style="width:100%; border-radius:10px;">
                            <div class="movie-title">{names[idx]}</div>
                            <div class="movie-rating">⭐ {ratings[idx]}</div>
                            <div class="movie-desc">{overviews[idx][:200]}...</div>
                        </a>
                    </div>
                """, unsafe_allow_html=True)
    else:
        st.warning("😕 No recommendations found.")
