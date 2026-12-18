
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
from poster_utils import resolve_live_poster

CSV_PATH = Path(__file__).parent / "movies.csv"


def main():
    df = pd.read_csv(CSV_PATH)

    if "poster_url" not in df.columns:
        df["poster_url"] = ""

    df["poster_url"] = df["poster_url"].fillna("").astype(str).str.strip()

    missing = [
        (idx, str(row["title"]), int(row["release_year"]))
        for idx, row in df.iterrows()
        if not row["poster_url"].startswith("http")
    ]

    print(f"Total movies: {len(df)}")
    print(f"Already have posters: {len(df) - len(missing)}")
    print(f"Searching for: {len(missing)} missing posters")

    found = 0

    def search(item):
        idx, title, year = item
        try:
            return idx, resolve_live_poster(title, year)
        except Exception:
            return idx, ""

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(search, item) for item in missing]

        for count, future in enumerate(as_completed(futures), 1):
            idx, url = future.result()

            if url:
                df.at[idx, "poster_url"] = url
                found += 1

            if count % 10 == 0 or count == len(missing):
                df.to_csv(CSV_PATH, index=False)
                print(f"Checked {count}/{len(missing)} | New posters: {found}")

    df.to_csv(CSV_PATH, index=False)
    total = df["poster_url"].str.startswith("http").sum()

    print("\nCompleted!")
    print(f"Total posters available: {total}/{len(df)}")


if __name__ == "__main__":
    main()
