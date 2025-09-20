import streamlit as st
from movie_recommender import prepare, recommend

st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("🎬 Movie Recommendation System (Content-based)")

@st.cache_data(show_spinner=False)
def load_data():
    movies, cosine_sim = prepare("data/tmdb_5000_movies.csv")
    return movies, cosine_sim

movies, cosine_sim = load_data()

st.markdown("Upload `tmdb_5000_movies.csv` into the `data/` folder before running.")
st.write("Choose a movie from the list and click **Recommend**.")

movie_choice = st.selectbox("Pick a movie:", movies["title"].values)

if st.button("Recommend"):
    recs = recommend(movie_choice, movies, cosine_sim, top_n=7)
    if not recs:
        st.warning("No recommendations found.")
    else:
        st.success("Top recommendations:")
        for i, r in enumerate(recs, start=1):
            st.write(f"{i}. {r}")
