"""
Shared poster lookup utilities for MovieVerse AI.
Uses free, public, no-API-key sources (Apple iTunes Search API and Wikipedia).
"""

import socket
import requests
import os

from dotenv import load_dotenv
load_dotenv()

TMDB_TOKEN = os.getenv("TMDB_TOKEN", "")

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/json,image/avif,image/webp,*/*",
    "Referer": "https://www.google.com/"
}


def check_internet_access() -> bool:
    """Fast DNS check so offline runs skip live HTTP requests cleanly."""
    try:
        socket.getaddrinfo("itunes.apple.com", 443)
        return True
    except OSError:
        return False


def fetch_itunes_poster(title: str, year: int) -> str:
    """Query Apple iTunes Search API (no API key required) for a movie poster."""
    try:
        resp = requests.get(
            "https://itunes.apple.com/search",
            params={"term": title, "media": "movie", "entity": "movie", "limit": 5},
            headers=HTTP_HEADERS,
            timeout=2.5,
        )
        if resp.status_code != 200:
            return ""
        results = resp.json().get("results", [])
        title_low = title.lower().strip()
        for item in results:
            track = str(item.get("trackName", "")).lower().strip()
            rel_year = str(item.get("releaseDate", ""))[:4]
            year_ok = rel_year.isdigit() and abs(int(rel_year) - int(year)) <= 2
            if (title_low in track or track in title_low) and year_ok:
                art = item.get("artworkUrl100", "")
                if art:
                    return art.replace("100x100bb", "600x600bb")
    except Exception:
        return ""
    return ""


def fetch_wikipedia_poster(title: str, year: int) -> str:
    """Query English Wikipedia API (no API key required) for a film poster image."""
    candidates = [
        f"{title} ({year} film)",
        f"{title} ({year} Indian film)",
        f"{title} (film)",
        title,
    ]
    if title.startswith("K.G.F"):
        candidates.insert(0, title.replace("K.G.F", "KGF"))
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": "|".join(candidates),
                "prop": "pageimages|images|categories",
                "piprop": "original|thumbnail",
                "pithumbsize": 500,
                "imlimit": 12,
                "cllimit": 15,
                "redirects": 1,
                "format": "json",
            },
            headers=HTTP_HEADERS,
            timeout=3.0,
        )
        if resp.status_code != 200:
            return ""
        pages = resp.json().get("query", {}).get("pages", {})
        best_page = None
        for p in pages.values():
            if "missing" in p:
                continue
            cats = " ".join(c["title"] for c in p.get("categories", [])).lower()
            if "film" in cats or str(year) in cats or "film)" in p.get("title", "").lower():
                best_page = p
                break
        if best_page is None:
            valid = [p for p in pages.values() if "missing" not in p]
            best_page = valid[0] if valid else None
        if not best_page:
            return ""

        thumb = best_page.get("thumbnail", {}).get("source") or best_page.get("original", {}).get("source", "")
        if thumb and not any(bad in thumb.lower() for bad in ["icon", "logo", "flag", "commons"]):
            return thumb

        img_titles = [
            im["title"]
            for im in best_page.get("images", [])
            if im["title"].lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            and not any(
                skip in im["title"].lower()
                for skip in ["commons-logo", "wikidata", "edit-clear", "crystal", "flag_of", "symbol"]
            )
        ]
        img_titles.sort(
            key=lambda s: (0 if any(k in s.lower() for k in ["poster", "cover", "theatrical"]) else 1, len(s))
        )
        if img_titles:
            img_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": img_titles[0],
                    "prop": "imageinfo",
                    "iiprop": "url",
                    "iiurlwidth": 500,
                    "format": "json",
                },
                headers=HTTP_HEADERS,
                timeout=3.0,
            )
            if img_resp.status_code == 200:
                for ip in img_resp.json().get("query", {}).get("pages", {}).values():
                    info = ip.get("imageinfo", [{}])[0]
                    url = info.get("thumburl") or info.get("url", "")
                    if url:
                        return url
    except Exception:
        return ""
    return ""


def resolve_live_poster(title: str, year: int) -> str:
    return (
        fetch_tmdb_poster(title, year)
        or fetch_itunes_poster(title, year)
        or fetch_wikipedia_poster(title, year)
    )
def fetch_tmdb_poster(title: str, year: int) -> str:
    """Fetch movie poster from TMDB."""
    if not TMDB_TOKEN or "YAHAN_APNA" in TMDB_TOKEN:
        return ""

    try:
        response = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={
                "query": title,
                "year": year,
                "include_adult": "false"
            },
            headers={
                "Authorization": f"Bearer {TMDB_TOKEN}",
                "accept": "application/json"
            },
            timeout=15
        )

        if response.status_code != 200:
            return ""

        results = response.json().get("results", [])

        if not results:
            return ""

        poster_path = results[0].get("poster_path")

        if poster_path:
            return f"https://image.tmdb.org/t/p/w500{poster_path}"

    except Exception:
        return ""

    return ""
