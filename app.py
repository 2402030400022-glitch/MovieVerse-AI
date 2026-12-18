"""
MovieVerse AI – Movie Recommendation System
===========================================
A beginner-friendly Content-Based Movie Recommendation System built with
Python, Streamlit, Pandas, NumPy, and Scikit-learn.

Core ML Pipeline:
1. Load local movie dataset (movies.csv) with 327 unique movies.
2. Combine movie genres, overview, and keywords into a single text feature.
3. Convert text features into numerical vectors using TF-IDF Vectorization.
4. Compute pairwise similarity between all movies using Cosine Similarity.
5. Recommend the top-N most similar movies for any selected title.
"""

import base64
from concurrent.futures import ThreadPoolExecutor
import html
from pathlib import Path
import textwrap

import altair as alt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

from poster_utils import check_internet_access, resolve_live_poster


# ---------------------------------------------------------------------------
# 1. Page Configuration & Enhanced Dark Cinema Theme Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MovieVerse AI – Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Global dark cinema background & typography */
.stApp {
    background: radial-gradient(circle at 12% 8%, rgba(229, 9, 20, 0.12) 0%, rgba(24, 28, 48, 0.85) 28%, #0b0f19 62%, #060911 100%);
    color: #f8fafc;
}

/* Hero header banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(229, 9, 20, 0.24) 0%, rgba(19, 26, 44, 0.94) 55%, rgba(245, 158, 11, 0.16) 100%);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 20px;
    padding: 1.7rem 2rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.42);
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #ffffff 0%, #fda4af 52%, #fbbf24 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    color: #cbd5e1;
    font-size: 1.0rem;
    margin-top: 0.45rem;
    margin-bottom: 0;
}

/* KPI metric cards */
.kpi-card {
    background: linear-gradient(180deg, rgba(22, 30, 48, 0.90) 0%, rgba(14, 20, 34, 0.92) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 15px;
    padding: 1rem 1.2rem;
    text-align: center;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.2;
}
.kpi-label {
    font-size: 0.80rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 0.25rem;
}

/* Responsive movie card grid */
.movie-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(225px, 1fr));
    gap: 1.25rem;
    margin-top: 0.75rem;
    margin-bottom: 1.5rem;
}
.movie-card {
    background: linear-gradient(180deg, rgba(22, 30, 48, 0.96) 0%, rgba(11, 16, 28, 0.99) 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 16px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.36);
}
.movie-card:hover {
    border-color: rgba(229, 9, 20, 0.65);
    transform: translateY(-4px);
    box-shadow: 0 18px 36px rgba(229, 9, 20, 0.14);
}
.poster-frame {
    position: relative;
    width: 100%;
    aspect-ratio: 2 / 3;
    overflow: hidden;
    background: #0d1322;
}
.poster-frame img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    transition: transform 0.35s ease;
}
.movie-card:hover .poster-frame img {
    transform: scale(1.04);
}
.poster-overlay-top {
    position: absolute;
    top: 0.6rem;
    left: 0.6rem;
    right: 0.6rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    pointer-events: none;
}
.poster-overlay-bottom {
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    padding: 1.5rem 0.75rem 0.55rem 0.75rem;
    background: linear-gradient(180deg, rgba(11, 15, 25, 0) 0%, rgba(11, 15, 25, 0.92) 100%);
    font-size: 0.75rem;
    font-weight: 600;
    color: #e2e8f0;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.pill-float {
    padding: 0.22rem 0.55rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 700;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.45);
}
.pill-rating {
    background: rgba(15, 23, 42, 0.85);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.55);
}
.pill-match {
    background: rgba(6, 78, 59, 0.88);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.55);
}
.pill-industry {
    background: rgba(127, 29, 29, 0.86);
    color: #fecdd3;
    border: 1px solid rgba(229, 9, 20, 0.55);
}
.card-body {
    padding: 0.85rem 0.95rem 0.95rem 0.95rem;
    display: flex;
    flex-direction: column;
    flex: 1;
}
.card-title {
    font-size: 1.03rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0 0 0.4rem 0;
    line-height: 1.3;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-bottom: 0.55rem;
}
.badge {
    display: inline-block;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    background: rgba(148, 163, 184, 0.14);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.22);
}
.badge-industry {
    background: rgba(229, 9, 20, 0.18);
    color: #fda4af;
    border: 1px solid rgba(229, 9, 20, 0.38);
}
.badge-rating {
    background: rgba(245, 158, 11, 0.18);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.38);
}
.badge-live {
    background: rgba(56, 189, 248, 0.15);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
}
.card-overview {
    font-size: 0.81rem;
    color: #94a3b8;
    line-height: 1.45;
    margin: 0;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

/* Detailed Movie Information section */
.detail-poster-wrap {
    width: 100%;
    aspect-ratio: 2 / 3;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.52);
    background: #0d1322;
}
.detail-poster-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.spotlight-box {
    background: linear-gradient(135deg, rgba(24, 33, 54, 0.95) 0%, rgba(12, 17, 29, 0.98) 100%);
    border: 1px solid rgba(229, 9, 20, 0.32);
    border-radius: 18px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.42);
}
.fact-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 0.7rem;
    margin-top: 1rem;
}
.fact-item {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 0.65rem 0.8rem;
}
.fact-label {
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
}
.fact-value {
    font-size: 0.95rem;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 0.15rem;
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background-color: #0e1422;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Constants & Genre Poster Palettes
# ---------------------------------------------------------------------------
DATA_PATH = Path(__file__).parent / "movies.csv"

CORE_GENRES = ["Action", "Comedy", "Horror", "Romance", "Thriller", "Drama"]
CORE_LANGUAGES = ["Hindi", "English", "Tamil", "Telugu"]
INDUSTRIES = ["Bollywood", "Hollywood", "South Indian"]

GENRE_PALETTES = {
    "Action": ("#7f1d1d", "#1e1b4b", "#f97316", "⚡"),
    "Comedy": ("#78350f", "#312e81", "#fbbf24", "🎭"),
    "Horror": ("#1f2937", "#450a0a", "#ef4444", "🕯️"),
    "Romance": ("#831843", "#3b0764", "#f472b6", "♥"),
    "Thriller": ("#0f172a", "#134e4a", "#2dd4bf", "🔍"),
    "Drama": ("#1e293b", "#4c1d95", "#a78bfa", "🎬"),
    "Sci-Fi": ("#0c4a6e", "#1e1b4b", "#38bdf8", "🚀"),
    "Crime": ("#3f1d2b", "#111827", "#f87171", "🕶️"),
    "Adventure": ("#14532d", "#1e293b", "#4ade80", "🧭"),
    "Fantasy": ("#4c1d95", "#0f172a", "#c084fc", "✨"),
    "Biography": ("#451a03", "#1e293b", "#f59e0b", "📖"),
}


# ---------------------------------------------------------------------------
# 3. Data Loading & Preprocessing
# ---------------------------------------------------------------------------
@st.cache_data
def load_movies_data(csv_path: Path) -> pd.DataFrame:
    """Load, clean, and deduplicate the local movie dataset."""
    df = pd.read_csv(csv_path)

    if "poster_url" not in df.columns:
        df["poster_url"] = ""

    for col in ["title", "industry", "language", "genres", "overview", "keywords", "poster_url"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Keep only unique, non-empty movie titles so dropdown options and matrix indices stay 1:1
    df = df[df["title"] != ""].drop_duplicates(subset=["title"], keep="first").reset_index(drop=True)

    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(2020).astype(int)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(7.0).astype(float)
    df["genre_list"] = df["genres"].apply(lambda g: tuple(part.strip() for part in g.split() if part.strip()))

    # Combine genres, overview, and keywords into one text column for TF-IDF.
    df["combined_features"] = (
        df["genres"] + " " + df["genres"] + " " + df["overview"] + " " + df["keywords"]
    ).str.lower()

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. AI/ML Recommendation Engine (TF-IDF + Cosine Similarity)
# ---------------------------------------------------------------------------
@st.cache_data
def build_similarity_model(df: pd.DataFrame):
    """
    Build the TF-IDF matrix and Cosine Similarity matrix.

    Returns:
        vectorizer: Fitted TfidfVectorizer instance.
        tfidf_matrix: Sparse TF-IDF feature matrix (n_movies x n_features).
        similarity_matrix: Dense NumPy array of pairwise cosine similarities.
    """
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
    )
    tfidf_matrix = vectorizer.fit_transform(df["combined_features"])
    similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return vectorizer, tfidf_matrix, similarity_matrix


def get_recommendations(
    movie_title: str,
    df: pd.DataFrame,
    similarity_matrix: np.ndarray,
    top_n: int = 6,
    allowed_indices: list[int] | None = None,
) -> pd.DataFrame:
    """
    Return the top-N most similar movies to `movie_title` using Cosine Similarity.
    If `allowed_indices` is provided, candidates are restricted to those row indices.
    """
    matches = df.index[df["title"] == movie_title].tolist()
    if not matches:
        return pd.DataFrame()

    target_idx = matches[0]
    sim_scores = list(enumerate(similarity_matrix[target_idx]))
    sim_scores = sorted(sim_scores, key=lambda item: item[1], reverse=True)

    allowed_set = set(allowed_indices) if allowed_indices is not None else None
    selected = []
    for idx, score in sim_scores:
        if idx == target_idx:
            continue
        if allowed_set is not None and idx not in allowed_set:
            continue
        selected.append((idx, float(score)))
        if len(selected) >= top_n:
            break

    if not selected:
        return pd.DataFrame()

    rec_indices = [idx for idx, _ in selected]
    rec_scores = [score for _, score in selected]

    result = df.iloc[rec_indices].copy()
    result["similarity_score"] = rec_scores
    return result


def filter_movies(
    df: pd.DataFrame,
    industries: list[str],
    languages: list[str],
    genres: list[str],
    min_rating: float,
    search_query: str = "",
) -> pd.DataFrame:
    """Filter the movie DataFrame based on user-selected criteria."""
    filtered = df.copy()

    if industries:
        filtered = filtered[filtered["industry"].isin(industries)]

    if languages:
        filtered = filtered[filtered["language"].isin(languages)]

    if genres:
        selected_genres = set(genres)
        filtered = filtered[
            filtered["genre_list"].apply(lambda g_list: bool(selected_genres.intersection(g_list)))
        ]

    filtered = filtered[filtered["rating"] >= min_rating]

    if search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["title"].str.lower().str.contains(q, regex=False)
            | filtered["genres"].str.lower().str.contains(q, regex=False)
            | filtered["overview"].str.lower().str.contains(q, regex=False)
            | filtered["keywords"].str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    return filtered


# ---------------------------------------------------------------------------
# 5. Real Movie Poster Resolver & Clean Offline SVG Placeholder
# ---------------------------------------------------------------------------
@st.cache_data(ttl=120)
def has_internet_access() -> bool:
    """Fast DNS check so offline/sandboxed runs skip live HTTP requests cleanly."""
    return check_internet_access()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_live_poster_url(title: str, year: int) -> str:
    """Resolve a real movie poster URL from free public sources (iTunes -> Wikipedia)."""
    return resolve_live_poster(title, year)


def build_poster_placeholder_uri(movie: pd.Series) -> str:
    """
    Generate a clean 2:3 cinematic SVG placeholder poster as a base64 data URI.
    Used whenever a poster URL is unavailable or fails to load in the browser.
    """
    primary_genre = movie["genre_list"][0] if movie["genre_list"] else "Drama"
    color_top, color_bottom, accent, icon = GENRE_PALETTES.get(
        primary_genre, ("#1e293b", "#0f172a", "#38bdf8", "🎬")
    )

    safe_title = html.escape(str(movie["title"]))
    wrapped = textwrap.wrap(safe_title, width=16)[:3]
    if len(textwrap.wrap(safe_title, width=16)) > 3:
        wrapped[-1] = wrapped[-1][:13] + "..."

    title_svg_lines = ""
    start_y = 218 if len(wrapped) == 1 else (202 if len(wrapped) == 2 else 186)
    for i, line in enumerate(wrapped):
        y_pos = start_y + i * 28
        title_svg_lines += (
            f'<text x="150" y="{y_pos}" text-anchor="middle" '
            f'font-family="Segoe UI, Arial, sans-serif" font-size="21" font-weight="800" '
            f'fill="#F8FAFC">{line}</text>'
        )

    industry_label = html.escape(str(movie["industry"]).upper())
    language_label = html.escape(str(movie["language"]).upper())
    genres_label = html.escape(" • ".join(movie["genre_list"][:3]))
    year_val = int(movie["release_year"])
    rating_val = f"{float(movie['rating']):.1f}"
    grad_id = f"bg_{int(movie['movie_id'])}"

    perforations = ""
    for y in range(20, 435, 30):
        perforations += (
            f'<rect x="10" y="{y}" width="8" height="14" rx="2" fill="rgba(255,255,255,0.12)"/>'
            f'<rect x="282" y="{y}" width="8" height="14" rx="2" fill="rgba(255,255,255,0.12)"/>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="300" height="450" viewBox="0 0 300 450">
  <defs>
    <linearGradient id="{grad_id}" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{color_top}"/>
      <stop offset="100%" stop-color="{color_bottom}"/>
    </linearGradient>
  </defs>
  <rect width="300" height="450" fill="url(#{grad_id})"/>
  <rect x="24" y="18" width="252" height="414" rx="12" fill="rgba(7,10,18,0.36)" stroke="rgba(255,255,255,0.14)" stroke-width="1"/>
  {perforations}
  <rect x="42" y="38" width="216" height="26" rx="13" fill="rgba(255,255,255,0.11)"/>
  <text x="150" y="55" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10.5" font-weight="700" letter-spacing="1.2" fill="{accent}">{industry_label} • {language_label}</text>
  <circle cx="150" cy="126" r="36" fill="rgba(255,255,255,0.08)" stroke="{accent}" stroke-width="2"/>
  <text x="150" y="138" text-anchor="middle" font-size="32">{icon}</text>
  {title_svg_lines}
  <line x1="68" y1="298" x2="232" y2="298" stroke="rgba(255,255,255,0.18)" stroke-width="1"/>
  <text x="150" y="324" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="600" fill="#CBD5E1">{genres_label}</text>
  <rect x="52" y="356" width="84" height="34" rx="8" fill="rgba(255,255,255,0.10)"/>
  <text x="94" y="378" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700" fill="#E2E8F0">{year_val}</text>
  <rect x="164" y="356" width="84" height="34" rx="8" fill="rgba(245,158,11,0.20)" stroke="rgba(245,158,11,0.55)" stroke-width="1"/>
  <text x="206" y="378" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="800" fill="#FCD34D">★ {rating_val}</text>
</svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{encoded}"


def resolve_posters_for_dataframe(df_subset: pd.DataFrame, fetch_online: bool) -> dict[int, tuple[str, bool]]:
    """
    Resolve `(poster_src, is_real_poster)` for each movie row in `df_subset`.
    Falls back cleanly to SVG placeholder whenever a real poster is unavailable.
    """
    resolved: dict[int, tuple[str, bool]] = {}
    missing_rows = []

    for idx, row in df_subset.iterrows():
        csv_url = str(row.get("poster_url", "")).strip()
        if csv_url.startswith("http"):
            resolved[idx] = (csv_url, True)
        else:
            missing_rows.append((idx, str(row["title"]), int(row["release_year"])))

    if missing_rows and fetch_online and has_internet_access():
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = {
                idx: pool.submit(fetch_live_poster_url, title, year)
                for idx, title, year in missing_rows
            }
            for idx, fut in futures.items():
                try:
                    live_url = fut.result(timeout=4.0)
                except Exception:
                    live_url = ""
                if live_url:
                    resolved[idx] = (live_url, True)

    for idx, row in df_subset.iterrows():
        if idx not in resolved:
            resolved[idx] = (build_poster_placeholder_uri(row), False)

    return resolved


def build_movie_card_html(
    movie: pd.Series,
    poster_src: str,
    placeholder_uri: str,
    similarity_score: float | None = None,
) -> str:
    """Build compact zero-indent HTML for a single dark-themed movie card."""
    safe_title = html.escape(str(movie["title"]))
    safe_industry = html.escape(str(movie["industry"]))
    safe_language = html.escape(str(movie["language"]))
    safe_overview = html.escape(str(movie["overview"]))
    safe_poster = html.escape(poster_src, quote=True)
    safe_fallback = html.escape(placeholder_uri, quote=True)

    if similarity_score is not None:
        match_pct = int(round(similarity_score * 100))
        top_left_pill = f'<span class="pill-float pill-match">{match_pct}% Match</span>'
    else:
        top_left_pill = f'<span class="pill-float pill-industry">{safe_industry}</span>'

    genre_badges = "".join(f'<span class="badge">{html.escape(g)}</span>' for g in movie["genre_list"])

    return (
        f'<div class="movie-card">'
        f'<div class="poster-frame">'
        f'<img src="{safe_poster}" alt="{safe_title} poster" loading="lazy" '
        f'onerror="this.onerror=null;this.src=\'{safe_fallback}\';"/>'
        f'<div class="poster-overlay-top">{top_left_pill}'
        f'<span class="pill-float pill-rating">★ {movie["rating"]:.1f}</span></div>'
        f'<div class="poster-overlay-bottom"><span>{int(movie["release_year"])}</span>'
        f'<span>{safe_language}</span></div>'
        f'</div>'
        f'<div class="card-body">'
        f'<div class="card-title">{safe_title}</div>'
        f'<div class="badge-row">{genre_badges}</div>'
        f'<p class="card-overview">{safe_overview}</p>'
        f'</div>'
        f'</div>'
    )


def render_movie_grid(df_movies: pd.DataFrame, fetch_online: bool, show_similarity: bool = False):
    """Display movies in an attractive, responsive CSS grid with real posters & clean placeholders."""
    if df_movies.empty:
        st.warning("No movies match your current filters. Try relaxing the genre, language, or rating filter.")
        return

    poster_map = resolve_posters_for_dataframe(df_movies, fetch_online=fetch_online)
    cards_html = []
    for idx, movie in df_movies.iterrows():
        poster_src, _ = poster_map[idx]
        placeholder_uri = build_poster_placeholder_uri(movie)
        score = float(movie["similarity_score"]) if show_similarity and "similarity_score" in movie else None
        cards_html.append(build_movie_card_html(movie, poster_src, placeholder_uri, similarity_score=score))

    st.markdown(f'<div class="movie-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 6. Load Data & Initialize Model
# ---------------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error(f"Dataset not found at {DATA_PATH}. Please make sure movies.csv is in the project folder.")
    st.stop()

movies_df = load_movies_data(DATA_PATH)
all_movie_titles = sorted(movies_df["title"].unique().tolist())
present_languages = set(movies_df["language"].unique())
LANGUAGES = [l for l in CORE_LANGUAGES if l in present_languages] + sorted(
    present_languages - set(CORE_LANGUAGES)
)
tfidf_vectorizer, tfidf_matrix, cosine_sim_matrix = build_similarity_model(movies_df)


# ---------------------------------------------------------------------------
# 7. Sidebar Navigation & Filters
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🎬 MovieVerse AI")
st.sidebar.caption("Content-Based Recommender • TF-IDF & Cosine Similarity")

page = st.sidebar.radio(
    "Navigate",
    ["🎯 Movie Recommender", "📊 Data Exploration", "🧠 How the AI Works"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎛️ Filter Movies")

selected_industries = st.sidebar.multiselect(
    "Industry",
    options=INDUSTRIES,
    default=INDUSTRIES,
)

selected_languages = st.sidebar.multiselect(
    "Language",
    options=LANGUAGES,
    default=LANGUAGES,
)

all_genres = sorted({g for g_list in movies_df["genre_list"] for g in g_list})
ordered_genres = [g for g in CORE_GENRES if g in all_genres] + [g for g in all_genres if g not in CORE_GENRES]

selected_genres = st.sidebar.multiselect(
    "Genre",
    options=ordered_genres,
    default=[],
    placeholder="All genres (or pick Action, Comedy, Horror...)",
)

min_rating = st.sidebar.slider(
    "Minimum IMDb Rating",
    min_value=1.0,
    max_value=9.0,
    value=1.0,
    step=0.1,
)

num_recommendations = st.sidebar.slider(
    "Number of Recommendations",
    min_value=3,
    max_value=12,
    value=6,
    step=1,
)

apply_filters_to_recs = st.sidebar.checkbox(
    "Apply sidebar filters to recommendations",
    value=False,
    help="When enabled, recommended movies will also obey the Industry, Language, Genre, and Rating filters.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🖼️ Poster Experience")
fetch_live_posters = st.sidebar.checkbox(
    "Auto-fetch real posters online",
    value=True,
    help="Uses free public iTunes & Wikipedia sources (no paid API key). Falls back to clean placeholders offline.",
)


# ---------------------------------------------------------------------------
# 8. Hero Header & Top KPIs
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1 class="hero-title">MovieVerse AI – Movie Recommendation System</h1>
        <p class="hero-subtitle">
            Discover Bollywood, Hollywood &amp; South Indian cinema powered by
            <b>TF-IDF Vectorization</b> and <b>Cosine Similarity</b> — 327 curated movies with real posters &amp; clean fallbacks.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{len(movies_df)}</div><div class="kpi-label">Total Movies</div></div>',
        unsafe_allow_html=True,
    )
with kpi2:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{movies_df["industry"].nunique()}</div><div class="kpi-label">Industries</div></div>',
        unsafe_allow_html=True,
    )
with kpi3:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{movies_df["language"].nunique()}</div><div class="kpi-label">Languages</div></div>',
        unsafe_allow_html=True,
    )
with kpi4:
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-value">★ {movies_df["rating"].mean():.2f}</div><div class="kpi-label">Avg IMDb Rating</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("")


# ---------------------------------------------------------------------------
# 9. Page 1: Movie Recommender, Detailed Info & Responsive Grid
# ---------------------------------------------------------------------------
if page == "🎯 Movie Recommender":
    filtered_catalog = filter_movies(
        movies_df,
        industries=selected_industries,
        languages=selected_languages,
        genres=selected_genres,
        min_rating=min_rating,
    )

    st.subheader("🔎 Search & Get AI Movie Recommendations")

    search_col, select_col = st.columns([1.1, 1.4], gap="large")
    with search_col:
        search_text = st.text_input(
            "Search catalog by title, genre, or keyword",
            placeholder="Try: K.G.F, Pushpa, Avengers, Interstellar, ghost, heist...",
            help="Filters the Browse Catalog below without restricting the movie selection dropdown.",
        )

    searchable_df = filter_movies(
        movies_df,
        industries=selected_industries,
        languages=selected_languages,
        genres=selected_genres,
        min_rating=min_rating,
        search_query=search_text,
    )

    with select_col:
        selected_movie = st.selectbox(
            "Select a movie you like",
            options=all_movie_titles,
            index=0,
            key="selected_movie_title",
            help=f"All {len(all_movie_titles)} unique movies from movies.csv are available here.",
        )

    # Compute AI Recommendations first so top match appears in Detailed Movie Info
    allowed_idx = filtered_catalog.index.tolist() if apply_filters_to_recs else None
    recommendations_df = get_recommendations(
        movie_title=selected_movie,
        df=movies_df,
        similarity_matrix=cosine_sim_matrix,
        top_n=num_recommendations,
        allowed_indices=allowed_idx,
    )

    # Detailed Movie Information Section
    target_row_df = movies_df[movies_df["title"] == selected_movie].iloc[[0]]
    target_movie = target_row_df.iloc[0]
    target_poster_map = resolve_posters_for_dataframe(target_row_df, fetch_online=fetch_live_posters)
    target_poster_src, is_real_poster = target_poster_map[target_row_df.index[0]]
    target_placeholder_uri = build_poster_placeholder_uri(target_movie)

    top_match_title = recommendations_df.iloc[0]["title"] if not recommendations_df.empty else "N/A"
    top_match_pct = (
        f"{int(round(float(recommendations_df.iloc[0]['similarity_score']) * 100))}%"
        if not recommendations_df.empty
        else "—"
    )

    st.markdown("### 🎬 Detailed Movie Information")
    spot_left, spot_right = st.columns([1, 2.5], gap="large")
    with spot_left:
        safe_target_title = html.escape(target_movie["title"])
        safe_target_src = html.escape(target_poster_src, quote=True)
        safe_target_fallback = html.escape(target_placeholder_uri, quote=True)
        st.markdown(
            f'<div class="detail-poster-wrap">'
            f'<img src="{safe_target_src}" alt="{safe_target_title} poster" '
            f'onerror="this.onerror=null;this.src=\'{safe_target_fallback}\';"/>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with spot_right:
        genre_pills = "".join(f'<span class="badge">{html.escape(g)}</span>' for g in target_movie["genre_list"])
        keyword_pills = "".join(
            f'<span class="badge">#{html.escape(k)}</span>'
            for k in target_movie["keywords"].split()[:12]
        )
        poster_badge = (
            '<span class="badge badge-live">Real Movie Poster</span>'
            if is_real_poster
            else '<span class="badge">Cinematic Placeholder</span>'
        )
        detail_html = (
            f'<div class="spotlight-box">'
            f'<div class="badge-row">'
            f'<span class="badge badge-industry">{html.escape(target_movie["industry"])} • {html.escape(target_movie["language"])}</span>'
            f'<span class="badge badge-rating">★ {target_movie["rating"]:.1f} / 10</span>'
            f'<span class="badge">Released {int(target_movie["release_year"])}</span>'
            f'{poster_badge}'
            f'</div>'
            f'<h2 style="margin: 0.25rem 0 0.55rem 0; color: #f8fafc;">{safe_target_title}</h2>'
            f'<div class="badge-row">{genre_pills}</div>'
            f'<p style="color: #cbd5e1; font-size: 0.98rem; line-height: 1.62; margin: 0.7rem 0 0.9rem 0;">'
            f'{html.escape(target_movie["overview"])}'
            f'</p>'
            f'<div style="color: #94a3b8; font-size: 0.80rem; margin-bottom: 0.35rem;"><b>Keywords used by TF-IDF:</b></div>'
            f'<div class="badge-row">{keyword_pills}</div>'
            f'<div class="fact-grid">'
            f'<div class="fact-item"><div class="fact-label">Release Year</div><div class="fact-value">{int(target_movie["release_year"])}</div></div>'
            f'<div class="fact-item"><div class="fact-label">IMDb Rating</div><div class="fact-value">★ {target_movie["rating"]:.1f} / 10</div></div>'
            f'<div class="fact-item"><div class="fact-label">Industry &amp; Lang</div><div class="fact-value">{html.escape(target_movie["industry"])} ({html.escape(target_movie["language"])})</div></div>'
            f'<div class="fact-item"><div class="fact-label">Top AI Match</div><div class="fact-value">{html.escape(str(top_match_title))} ({top_match_pct})</div></div>'
            f'</div>'
            f'</div>'
        )
        st.markdown(detail_html, unsafe_allow_html=True)

    st.markdown(f"### ✨ Top {len(recommendations_df)} AI Recommendations Similar to *{selected_movie}*")
    if apply_filters_to_recs:
        st.caption("Showing recommendations restricted by your active sidebar filters.")
    else:
        st.caption("Ranked across all 327 Bollywood, Hollywood & South Indian movies by TF-IDF Cosine Similarity.")

    render_movie_grid(recommendations_df, fetch_online=fetch_live_posters, show_similarity=True)

    st.markdown("---")
    st.markdown(f"### 🎞️ Browse Filtered Catalog ({len(searchable_df)} movies)")
    st.caption("Use the sidebar Industry, Language, Genre, and Rating filters or the search bar above to explore.")
    sorted_catalog = searchable_df.sort_values(by="rating", ascending=False)
    page_size = 24
    if len(sorted_catalog) > page_size:
        total_pages = (len(sorted_catalog) + page_size - 1) // page_size
        catalog_page = st.number_input(
            f"Catalog Page (showing {page_size} movies per page, {total_pages} pages total)",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
        )
        start_idx = (catalog_page - 1) * page_size
        end_idx = start_idx + page_size
        render_movie_grid(sorted_catalog.iloc[start_idx:end_idx], fetch_online=fetch_live_posters, show_similarity=False)
    else:
        render_movie_grid(sorted_catalog, fetch_online=fetch_live_posters, show_similarity=False)


# ---------------------------------------------------------------------------
# 10. Page 2: Data Exploration & Analytics
# ---------------------------------------------------------------------------
elif page == "📊 Data Exploration":
    st.subheader("📊 Dataset Exploration & Cinema Analytics")
    st.caption("Explore distributions across all 327 Bollywood, Hollywood, and South Indian movies in movies.csv.")

    explore_df = filter_movies(
        movies_df,
        industries=selected_industries,
        languages=selected_languages,
        genres=selected_genres,
        min_rating=min_rating,
    )

    if explore_df.empty:
        st.warning("No movies match the selected sidebar filters. Adjust filters to view charts.")
        st.stop()

    chart_col1, chart_col2 = st.columns(2, gap="large")

    with chart_col1:
        st.markdown("#### 🎭 Movies by Industry & Language")
        ind_lang_counts = (
            explore_df.groupby(["industry", "language"])
            .size()
            .reset_index(name="movie_count")
        )
        chart_ind = (
            alt.Chart(ind_lang_counts)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("industry:N", title="Industry"),
                y=alt.Y("movie_count:Q", title="Number of Movies"),
                color=alt.Color(
                    "language:N",
                    title="Language",
                    scale=alt.Scale(range=["#E50914", "#3B82F6", "#F59E0B", "#10B981", "#A855F7"]),
                ),
                tooltip=["industry", "language", "movie_count"],
            )
            .properties(height=340)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_ind, width="stretch")

    with chart_col2:
        st.markdown("#### 🏷️ Movies by Genre")
        exploded_genres = explore_df.explode("genre_list")
        genre_counts = (
            exploded_genres.groupby("genre_list")
            .size()
            .reset_index(name="movie_count")
            .sort_values("movie_count", ascending=False)
        )
        chart_genre = (
            alt.Chart(genre_counts)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#E50914")
            .encode(
                y=alt.Y("genre_list:N", sort="-x", title="Genre"),
                x=alt.X("movie_count:Q", title="Number of Movies"),
                tooltip=["genre_list", "movie_count"],
            )
            .properties(height=340)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_genre, width="stretch")

    chart_col3, chart_col4 = st.columns(2, gap="large")

    with chart_col3:
        st.markdown("#### ⭐ Rating Distribution")
        chart_rating = (
            alt.Chart(explore_df)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#F59E0B")
            .encode(
                x=alt.X("rating:Q", bin=alt.Bin(step=0.4), title="Rating"),
                y=alt.Y("count()", title="Movie Count"),
                tooltip=[alt.Tooltip("count()", title="Movies")],
            )
            .properties(height=320)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_rating, width="stretch")

    with chart_col4:
        st.markdown("#### 📅 Releases Over the Years")
        year_counts = (
            explore_df.groupby(["release_year", "industry"])
            .size()
            .reset_index(name="movie_count")
        )
        chart_years = (
            alt.Chart(year_counts)
            .mark_area(opacity=0.65)
            .encode(
                x=alt.X("release_year:O", title="Release Year"),
                y=alt.Y("movie_count:Q", title="Movies Released"),
                color=alt.Color(
                    "industry:N",
                    title="Industry",
                    scale=alt.Scale(range=["#E50914", "#38BDF8", "#10B981"]),
                ),
                tooltip=["release_year", "industry", "movie_count"],
            )
            .properties(height=320)
            .configure_view(strokeWidth=0)
        )
        st.altair_chart(chart_years, width="stretch")

    st.markdown("#### 🏆 Top 10 Highest-Rated Movies (Current Selection)")
    top_10 = explore_df.sort_values(by=["rating", "release_year"], ascending=[False, False]).head(10)
    chart_top10 = (
        alt.Chart(top_10)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            y=alt.Y("title:N", sort="-x", title="Movie Title"),
            x=alt.X("rating:Q", scale=alt.Scale(domain=[0, 10]), title="Rating"),
            color=alt.Color(
                "industry:N",
                title="Industry",
                scale=alt.Scale(range=["#E50914", "#38BDF8", "#10B981"]),
            ),
            tooltip=["title", "industry", "language", "genres", "release_year", "rating"],
        )
        .properties(height=360)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart_top10, width="stretch")

    with st.expander("📄 View Filtered Dataset Table & Download CSV"):
        display_cols = ["movie_id", "title", "industry", "language", "genres", "release_year", "rating", "overview"]
        st.dataframe(explore_df[display_cols], width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Download Filtered Movies CSV",
            data=explore_df[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="filtered_movies.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# 11. Page 3: How the AI Works (Educational Inspector)
# ---------------------------------------------------------------------------
else:
    st.subheader("🧠 How MovieVerse AI Works (Beginner Guide)")
    st.markdown(
        """
        MovieVerse AI uses **Content-Based Filtering**, a classic Machine Learning technique that recommends items
        similar to what a user likes based on item attributes—without needing user watch history.

        1. **Feature Engineering**: For every movie, we combine `genres + overview + keywords` into one text document.
        2. **TF-IDF Vectorization**: Scikit-learn's `TfidfVectorizer` converts text into numerical vectors, giving higher weight
           to distinctive words (e.g., *heist*, *wormhole*, *ghost*) and lower weight to common words.
        3. **Cosine Similarity**: We measure the angle between every pair of movie vectors (`0.0` = unrelated, `1.0` = identical).
        """
    )

    inspect_title = st.selectbox(
        "Inspect TF-IDF features & similarity math for:",
        options=all_movie_titles,
        key="inspect_movie_title",
    )
    inspect_idx = movies_df.index[movies_df["title"] == inspect_title][0]

    st.markdown("**1. Combined Text Feature (`genres + overview + keywords`):**")
    st.code(movies_df.loc[inspect_idx, "combined_features"], language="text")

    feature_names = np.array(tfidf_vectorizer.get_feature_names_out())
    movie_vector = tfidf_matrix[inspect_idx].toarray().flatten()
    top_term_indices = movie_vector.argsort()[::-1][:10]
    top_terms_df = pd.DataFrame(
        {
            "TF-IDF Term": feature_names[top_term_indices],
            "Weight": np.round(movie_vector[top_term_indices], 4),
        }
    )

    col_terms, col_sims = st.columns(2, gap="large")
    with col_terms:
        st.markdown("**2. Top 10 TF-IDF Terms for This Movie:**")
        st.dataframe(top_terms_df, width="stretch", hide_index=True)

    with col_sims:
        st.markdown("**3. Top 5 Cosine Similarity Matches:**")
        top_matches = get_recommendations(inspect_title, movies_df, cosine_sim_matrix, top_n=5)
        st.dataframe(
            top_matches[["title", "industry", "language", "genres", "similarity_score"]].assign(
                similarity_score=lambda d: d["similarity_score"].round(4)
            ),
            width="stretch",
            hide_index=True,
        )
