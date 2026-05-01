import pandas as pd

RAW_FILE = "data/movies.csv"
OUT_FILE = "data/movies_cleaned.csv"

df = pd.read_csv(RAW_FILE)

cols = [
    "title", "budget", "revenue", "popularity", "runtime",
    "vote_average", "vote_count", "genres", "release_date"
]

df = df[cols].dropna()

df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
df = df.dropna(subset=["release_date"])
df["release_year"] = df["release_date"].dt.year

# Remove rows with invalid or unrealistic values
df = df[
    (df["budget"] > 0) &
    (df["revenue"] > 0) &
    (df["runtime"] > 0) &
    (df["vote_count"] > 0)
]

# Fill missing genres with a placeholder
df["genres"] = df["genres"].fillna("Unknown")

print("Rows after cleaning:", len(df))
print("Missing values:")
print(df.isnull().sum())

df.to_csv(OUT_FILE, index=False)
print("Saved:", OUT_FILE)