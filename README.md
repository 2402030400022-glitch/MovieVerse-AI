# MovieVerse AI – Movie Recommendation System

A beginner-friendly **Content-Based Movie Recommendation System** built with **Python**, **Streamlit**, **Pandas**, **NumPy**, and **Scikit-learn**. It uses **TF-IDF Vectorization** and **Cosine Similarity** on a local CSV dataset of **327 unique movies** (`movies.csv`)—no paid API keys required.

## Features

- **Real Content-Based ML Engine**: Combines `genres`, `overview`, and `keywords` using `TfidfVectorizer` and `cosine_similarity` from `scikit-learn`.
- **Multi-Industry & Multi-Language Catalog (327 Movies)**: Includes **Bollywood** (`Hindi`), **Hollywood** (`English`), and **South Indian** (`Tamil`, `Telugu`, `Kannada`) movies.
- **Professional Poster Experience**: Displays real movie posters (`poster_url` + automatic no-key live lookup via Apple iTunes Search & Wikipedia when online) in a responsive dark-themed card grid, with a clean custom SVG placeholder fallback whenever a poster is unavailable or offline.
- **Detailed Movie Information**: Rich dark glassmorphism spotlight showing the poster, release year, IMDb rating, industry, language, genres, plot overview, TF-IDF keywords, and top AI match.
- **Interactive Search & Filters**: Filter by Genre (`Action`, `Comedy`, `Horror`, `Romance`, `Thriller`, `Drama`, and more), Language, Industry, and Minimum IMDb Rating.
- **Data Exploration & AI Inspector Pages**: Interactive Altair charts plus a live TF-IDF & Cosine Similarity breakdown.

## Project Structure

```text
MovieVerse_AI/
├── app.py                  # Main Streamlit app, responsive grid & TF-IDF engine
├── poster_utils.py         # Free public iTunes & Wikipedia poster lookup utilities
├── fetch_posters.py        # Optional script to cache all poster URLs into movies.csv
├── movies.csv              # Local dataset (327 unique movies)
├── requirements.txt        # Python dependencies
├── README.md               # Setup and run instructions
└── .streamlit/
    └── config.toml         # Dark theme configuration
```

## How to Run Locally

1. **Open a terminal** inside `E:\MovieVerse_AI`.
2. **(Optional) Pre-populate all 327 movie poster URLs into `movies.csv`** (uses free public iTunes & Wikipedia APIs, no API key required):
   ```powershell
   .\.venv\Scripts\python.exe fetch_posters.py
   ```
   *(You can also skip this step—`app.py` fetches posters on-demand online and shows clean placeholders offline.)*
3. **Run the Streamlit application**:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
4. Open the local URL shown in your terminal (usually `http://localhost:8501`) in your browser.
