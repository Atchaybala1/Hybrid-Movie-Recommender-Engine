Hybrid Movie Recommender Engine

A movie recommender that combines content-based filtering (genre similarity) with collaborative filtering (matrix factorisation using SVD) to suggest films that are similar to one you like and ranked for your taste.

How it works
Candidate generation: given a movie title, pick the 30 most similar movies using a genre-based similarity matrix.
Personalised re-ranking: sort those candidates by the user's predicted ratings from a truncated SVD (20 latent factors) of the user–movie rating matrix.
Fallback: if the user ID is unknown, return the content-based results.
movie title ──> 30 similar movies ──> re-rank by predicted rating ──> top N
                                              ▲
user ID ──> SVD predicted ratings ────────────┘
Dataset

dataset/merged_data.csv holds MovieLens ratings joined with movie details.

Ratings	Users	Movies
100,836	610	9,724

Columns: userId, movieId, rating, timestamp, title, genres

Data source: MovieLens by GroupLens Research.

Project structure
├── dataset/
│   └── merged_data.csv              # ratings and movie details
├── src/
│   ├── Collaborative_Filtering.py   # SVD rating prediction
│   ├── hybrid_recommend.py          # hybrid recommendation logic
│   └── recommender.py               # MovieRecommender class
└── trained_model/                   # location for model artefacts
