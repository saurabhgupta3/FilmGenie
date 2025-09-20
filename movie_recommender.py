import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def _safe_parse_list_of_dicts(text):
    """Parse strings like "[{'id':...,'name':'Action'}, ...]" to 'Action ...'"""
    if pd.isna(text) or not isinstance(text, str) or text.strip() == "":
        return ""
    try:
        data = ast.literal_eval(text)
        if isinstance(data, list):
            names = [d.get("name", "") for d in data if isinstance(d, dict)]
            return " ".join([n for n in names if n])
    except Exception:
        return ""
    return ""

def load_and_prepare(csv_path="data/tmdb_5000_movies.csv"):
    movies = pd.read_csv(csv_path)
    
    for col in ["title", "overview", "genres", "keywords"]:
        if col not in movies.columns:
            movies[col] = ""


    movies["genres_parsed"] = movies["genres"].apply(_safe_parse_list_of_dicts)
    movies["keywords_parsed"] = movies["keywords"].apply(_safe_parse_list_of_dicts)

  
    movies["overview"] = movies["overview"].fillna("")
    movies["tags"] = (
        movies["title"].fillna("")
        + " "
        + movies["overview"]
        + " "
        + movies["genres_parsed"]
        + " "
        + movies["keywords_parsed"]
    )
    movies["tags"] = movies["tags"].str.lower()

    return movies.reset_index(drop=True)

def build_similarity_matrix(movies):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(movies["tags"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

def prepare(csv_path="data/tmdb_5000_movies.csv"):
    movies = load_and_prepare(csv_path)
    cosine_sim = build_similarity_matrix(movies)
    return movies, cosine_sim

def recommend(movie_title, movies, cosine_sim, top_n=5):

    titles_lower = movies["title"].str.lower()
    movie_title_lower = movie_title.lower()
    if movie_title_lower not in titles_lower.values:
        return []
    idx = titles_lower[titles_lower == movie_title_lower].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]
    indices = [i[0] for i in sim_scores]
    return movies["title"].iloc[indices].tolist()

if __name__ == "__main__":
    movies, cos = prepare()
    print("Sample recommendations for 'Avatar':")
    print(recommend("Avatar", movies, cos, 5))
