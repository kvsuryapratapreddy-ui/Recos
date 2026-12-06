from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def validate_data(ratings, movies):
    """Validate schema, rating bounds, duplicates, and movie ID integrity."""
    required_rating_cols = {"userId", "movieId", "rating", "timestamp"}
    required_movie_cols = {"movieId", "title", "genres"}

    if not required_rating_cols.issubset(ratings.columns):
        missing = required_rating_cols - set(ratings.columns)
        raise ValueError(f"ratings.csv is missing required columns: {missing}")

    if not required_movie_cols.issubset(movies.columns):
        missing = required_movie_cols - set(movies.columns)
        raise ValueError(f"movies.csv is missing required columns: {missing}")

    if ratings[list(required_rating_cols)].isna().any().any():
        raise ValueError("ratings.csv contains missing values.")

    if ratings.duplicated(subset=["userId", "movieId"]).any():
        raise ValueError("ratings.csv contains duplicate (userId, movieId) pairs.")

    if not ratings["rating"].between(0.5, 5.0).all():
        raise ValueError("ratings.csv contains ratings outside [0.5, 5.0].")

    unmapped_movies = set(ratings["movieId"]) - set(movies["movieId"])
    if unmapped_movies:
        raise ValueError(
            f"ratings.csv references {len(unmapped_movies)} unknown movieId(s)."
        )


def load_data(data_dir=None, validate=True):
    """Load and optionally validate MovieLens ratings and movie metadata."""
    data_path = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    ratings = pd.read_csv(data_path / "ratings.csv")
    movies = pd.read_csv(data_path / "movies.csv")

    if validate:
        validate_data(ratings, movies)

    return ratings, movies


def split_ratings(ratings, test_size=0.2, random_state=7):
    """Split ratings into train and test sets."""
    return train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
    )


def build_user_movie_matrix(ratings):
    """Create a user-by-movie matrix containing ratings."""
    return ratings.pivot(
        index="userId",
        columns="movieId",
        values="rating",
    )