from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(data_dir="data"):
    """Load MovieLens ratings and movie metadata."""
    data_path = Path(data_dir)
    ratings = pd.read_csv(data_path / "ratings.csv")
    movies = pd.read_csv(data_path / "movies.csv")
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
