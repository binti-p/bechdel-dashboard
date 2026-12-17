
import os
import json
import time
import html

import numpy as np
import pandas as pd
import requests

from pathlib import Path
from logging import basicConfig, info, warning, INFO


# CONFIGURATION

API_KEY = os.getenv("TMDB_API_KEY")
DATA_URL = (
    "https://raw.githubusercontent.com/fivethirtyeight/data/"
    "master/bechdel/movies.csv"
)
TMDB_URL = "https://api.themoviedb.org/3"
CACHE_FILE = Path(__file__).resolve().parent / "tmdb_cache.json"
OUTPUT_FILE = Path(__file__).resolve().parent / "bechdel_clean.csv"

TOP_GENRES = 12
SAVE_INTERVAL = 200

basicConfig(
    level=INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)


# DATA LOADING

if not API_KEY:
    raise EnvironmentError("Set your TMDB_API_KEY environment variable first.")

df = pd.read_csv(DATA_URL)
df = df.rename(columns={
    "budget_2013$": "budget_2013",
    "intgross_2013$": "intgross_2013"
})

df["title"] = df["title"].apply(html.unescape)
info("Loaded %s films from FiveThirtyEight.", len(df))


# IMDb IDs

def fix_id(imdb_id):
    return "tt" + str(imdb_id)[2:].lstrip("0").zfill(7)


df["imdb_id"] = df["imdb"].apply(fix_id)
fixed = (df["imdb"] != df["imdb_id"]).sum()
info("Corrected %s IMDb IDs.", fixed)


# TMDB GENRE LOOKUP

session = requests.Session()


def tmdb_get(endpoint, params):
    while True:
        response = session.get(
            f"{TMDB_URL}/{endpoint}",
            params={**params, "api_key": API_KEY},
            timeout=30
        )

        if response.status_code == 429:
            wait = int(response.headers.get("Retry-After", 2))
            warning("TMDB rate limit reached. Waiting %s seconds.", wait)
            time.sleep(wait)
            continue

        response.raise_for_status()
        return response.json()


genre_list = tmdb_get("genre/movie/list", {})["genres"]
genre_name = {genre["id"]: genre["name"] for genre in genre_list}

# Load cached results to avoid repeating API requests.
if CACHE_FILE.exists():
    with open(CACHE_FILE, encoding="utf-8") as file:
        cache = json.load(file)
else:
    cache = {}


def save_cache():
    with open(CACHE_FILE, "w", encoding="utf-8") as file:
        json.dump(cache, file)


new_requests = 0

for imdb_id in df["imdb_id"]:
    if imdb_id in cache:
        continue

    result = tmdb_get(
        f"find/{imdb_id}",
        {"external_source": "imdb_id"}
    )

    movies = result.get("movie_results", [])
    cache[imdb_id] = movies[0]["genre_ids"] if movies else []

    new_requests += 1

    if new_requests % SAVE_INTERVAL == 0:
        save_cache()
        info(
            "Fetched %s new films (%s total films).",
            new_requests, len(df)
        )

    time.sleep(0.05)

save_cache()
info("TMDB lookup complete. Fetched %s new films.", new_requests)


# GENRE COLUMNS

def get_genres(imdb_id):
    return [
        genre_name[genre_id]
        for genre_id in cache[imdb_id]
        if genre_id in genre_name
    ]


df["genres_all"] = df["imdb_id"].apply(
    lambda imdb_id: "|".join(get_genres(imdb_id))
)

df["primary_genre"] = df["imdb_id"].apply(
    lambda imdb_id: (
        get_genres(imdb_id)[0]
        if get_genres(imdb_id) else "Unknown"
    )
)

info("Added primary and complete genre information.")


# DASHBOARD COLUMNS

# Dubious results count as not passing.
df["pass_group"] = np.where(
    df["clean_test"] == "ok", "Pass", "Not pass"
)

# Gross per dollar of budget. Zero budgets have no defined ROI.
df["roi"] = (
    df["intgross_2013"]
    / df["budget_2013"].replace(0, np.nan)
)

info("%s films have no calculable ROI.", df["roi"].isna().sum())

# Group films into five-year periods.
edges = [1969, 1974, 1979, 1984, 1989, 1994, 1999, 2004, 2009, 2013]

labels = [
    "1970–74", "1975–79", "1980–84", "1985–89", "1990–94",
    "1995–99", "2000–04", "2005–09", "2010–13"
]

df["period"] = pd.cut(
    df["year"], bins=edges, labels=labels
).astype(str)

# Divide films into three similarly sized budget groups.
df["budget_tier"] = pd.qcut(
    df["budget_2013"].rank(method="first"),
    q=3,
    labels=["Low", "Mid", "High"]
).astype(str)

# Keep the TOP_GENRES genres with the most films (counting every genre of
# every film). All other genres are grouped into Other.
genre_counts = df["genres_all"].str.split("|").explode().value_counts()
top_genres = genre_counts.drop("", errors="ignore").head(TOP_GENRES).index
df["genre_group"] = np.where(
    df["primary_genre"].isin(top_genres),
    df["primary_genre"],
    "Other"
)

# Same grouping for genres_all. dict.fromkeys removes repeats, so a film with
# two small genres gets only one Other. A film with no genres gets Other.
def group_all_genres(genres_all):
    names = [g if g in top_genres else "Other" for g in genres_all.split("|") if g]
    return "|".join(dict.fromkeys(names)) or "Other"

df["genres_all"] = df["genres_all"].apply(group_all_genres)
info("Kept the %s most common genres and grouped the rest into Other.", TOP_GENRES)
# SAVE CLEANED DATA

columns = [
    "imdb_id", "title", "year", "period", "clean_test", "pass_group",
    "budget_2013", "intgross_2013", "roi", "budget_tier",
    "primary_genre", "genre_group", "genres_all"
]

clean = df[columns]
clean.to_csv(OUTPUT_FILE, index=False)

info("Saved %s with dimensions %s.", OUTPUT_FILE.name, clean.shape)
info("Genre counts:\n%s", clean["genre_group"].value_counts().to_string())
info("Data preparation complete.")
