import os

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ====================================
# Create Charts Folder
# ====================================

os.makedirs(
    "charts",
    exist_ok=True
)

# ====================================
# Load Dataset
# ====================================

df = pd.read_csv(
    "movies.csv"
)

print("\nDataset Preview")
print(df.head())

# ====================================
# Chart 1
# Genre Distribution
# ====================================

genre_counts = df["Genre"].value_counts()

plt.figure(figsize=(8,5))

genre_counts.plot(
    kind="bar"
)

plt.title(
    "Genre Distribution"
)

plt.xlabel("Genre")
plt.ylabel("Count")

plt.savefig(
    "charts/genre_distribution.png"
)

plt.close()

# ====================================
# TF-IDF
# ====================================

vectorizer = TfidfVectorizer()

genre_matrix = vectorizer.fit_transform(
    df["Genre"]
)

# ====================================
# Cosine Similarity
# ====================================

similarity = cosine_similarity(
    genre_matrix
)

# ====================================
# Recommendation Function
# ====================================

def recommend(movie_name):

    movie_name = movie_name.lower()

    movie_index = None

    for index, movie in enumerate(df["Movie"]):

        if movie.lower() == movie_name:

            movie_index = index

            break

    if movie_index is None:

        print(
            "Movie Not Found"
        )

        return

    similarity_scores = list(
        enumerate(
            similarity[movie_index]
        )
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    print(
        "\nRecommended Movies:"
    )

    count = 0

    for movie in similarity_scores[1:]:

        movie_idx = movie[0]

        print(
            df.iloc[movie_idx]["Movie"]
        )

        count += 1

        if count == 3:
            break

# ====================================
# Chart 2
# Top Movies
# ====================================

plt.figure(figsize=(8,5))

plt.bar(
    df["Movie"],
    range(
        1,
        len(df)+1
    )
)

plt.xticks(
    rotation=45
)

plt.title(
    "Movies Dataset"
)

plt.savefig(
    "charts/top_movies.png"
)

plt.close()

# ====================================
# User Input
# ====================================

print(
    "\n===== MOVIE RECOMMENDATION SYSTEM ====="
)

movie_name = input(
    "Enter Movie Name: "
)

recommend(
    movie_name
)

# ====================================
# Example Recommendation Chart
# ====================================

plt.figure(figsize=(6,5))

plt.bar(
    ["Recommendation"],
    [100]
)

plt.title(
    "Recommendation Generated"
)

plt.savefig(
    "charts/recommendation_example.png"
)

plt.close()

print(
    "\nCharts Generated:"
)

print(
    "charts/genre_distribution.png"
)

print(
    "charts/top_movies.png"
)

print(
    "charts/recommendation_example.png"
)