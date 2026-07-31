import pickle
import requests
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
# Get a free API key at https://www.themoviedb.org/settings/api
# Store it as a Hugging Face Space "Secret" named TMDB_API_KEY (recommended),
# or paste it directly below for local testing.
TMDB_API_KEY = st.secrets.get("TMDB_API_KEY", "YOUR_TMDB_API_KEY_HERE")
PLACEHOLDER_POSTER = "https://placehold.co/500x750/1c1c1c/ffffff?text=No+Poster"


# ----------------------------------------------------------------------------
# CACHED DATA LOADING
# ----------------------------------------------------------------------------
@st.cache_resource
def load_data():
    """Load the precomputed movies dataframe and similarity matrix."""
    movies = pickle.load(open("movies.pkl", "rb"))
    similarity = pickle.load(open("similarity.pkl", "rb"))

    # movies.pkl may be a dict (from df.to_dict()) — normalize to DataFrame
    if isinstance(movies, dict):
        movies = pd.DataFrame(movies)

    return movies, similarity


@st.cache_data(show_spinner=False)
def fetch_poster(movie_id: int) -> str:
    """Fetch a movie poster from TMDB. Falls back to a placeholder on failure."""
    if not movie_id or TMDB_API_KEY == "YOUR_TMDB_API_KEY_HERE":
        return PLACEHOLDER_POSTER
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500/{poster_path}"
        return PLACEHOLDER_POSTER
    except (requests.RequestException, ValueError):
        return PLACEHOLDER_POSTER


def recommend(movie_title: str, movies: pd.DataFrame, similarity):
    """Return top 5 recommended movie titles and poster URLs."""
    try:
        movie_index = movies[movies["title"] == movie_title].index[0]
    except IndexError:
        return [], []

    distances = similarity[movie_index]
    movie_list = sorted(
        list(enumerate(distances)), reverse=True, key=lambda x: x[1]
    )[1:6]

    names, posters = [], []
    for i, _score in movie_list:
        row = movies.iloc[i]
        names.append(row["title"])
        movie_id = row["movie_id"] if "movie_id" in movies.columns else row.get("id")
        posters.append(fetch_poster(movie_id))

    return names, posters


# ----------------------------------------------------------------------------
# CUSTOM STYLING
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        .main-title {
            font-size: 3rem;
            font-weight: 800;
            text-align: center;
            background: linear-gradient(90deg, #ff4b4b, #ff8f4b);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0;
        }
        .sub-title {
            text-align: center;
            color: #a0a0a0;
            font-size: 1.1rem;
            margin-top: 0;
            margin-bottom: 2rem;
        }
        .movie-card {
            text-align: center;
            padding: 10px;
            border-radius: 12px;
            transition: transform 0.2s ease-in-out;
        }
        .movie-card:hover {
            transform: scale(1.03);
        }
        .movie-card img {
            border-radius: 10px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.35);
        }
        .movie-name {
            font-weight: 600;
            font-size: 0.95rem;
            margin-top: 8px;
        }
        div.stButton > button {
            width: 100%;
            background: linear-gradient(90deg, #ff4b4b, #ff8f4b);
            color: white;
            font-weight: 700;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 0;
            font-size: 1.05rem;
        }
        div.stButton > button:hover {
            opacity: 0.9;
            color: white;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.markdown('<p class="main-title">🎬 CineMatch</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Discover your next favorite movie — powered by Machine Learning</p>',
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------------
try:
    movies_df, similarity_matrix = load_data()
    data_loaded = True
except FileNotFoundError:
    data_loaded = False
    st.error(
        "⚠️ Could not find `movies.pkl` / `similarity.pkl`. "
        "Please make sure both files are uploaded to the app's root directory."
    )

# ----------------------------------------------------------------------------
# MAIN UI
# ----------------------------------------------------------------------------
if data_loaded:
    col_search, col_button = st.columns([4, 1], vertical_alignment="bottom")

    with col_search:
        selected_movie = st.selectbox(
            "🔎 Search and select a movie you like:",
            options=movies_df["title"].values,
            index=None,
            placeholder="e.g. The Dark Knight",
        )

    with col_button:
        recommend_clicked = st.button("✨ Recommend", use_container_width=True)

    st.divider()

    if recommend_clicked:
        if not selected_movie:
            st.warning("Please select a movie first.")
        else:
            with st.spinner("Finding movies you'll love..."):
                names, posters = recommend(selected_movie, movies_df, similarity_matrix)

            if not names:
                st.error("Sorry, no recommendations found for that movie.")
            else:
                st.subheader(f"Because you liked *{selected_movie}*")
                cols = st.columns(5)
                for col, name, poster in zip(cols, names, posters):
                    with col:
                        st.markdown(
                            f"""
                            <div class="movie-card">
                                <img src="{poster}" width="100%">
                                <div class="movie-name">{name}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
    else:
        st.info("👆 Pick a movie above and hit **Recommend** to get started.")

# ----------------------------------------------------------------------------
# FOOTER
# ----------------------------------------------------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit • Content-based filtering with cosine similarity")
