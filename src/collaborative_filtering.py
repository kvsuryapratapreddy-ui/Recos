import numpy as np
import pandas as pd


class UserBasedCollaborativeFiltering:
    """
    Mean-centered, user-based collaborative filtering using Pearson
    correlation between users.
    """

    def __init__(self, train_ratings, min_common_ratings=5):
        self.train_ratings = train_ratings.copy()
        self.train_matrix = self.train_ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating",
        )
        self.user_means = self.train_matrix.mean(axis=1)
        self.movie_means = self.train_ratings.groupby("movieId")["rating"].mean()

        # Pandas computes pairwise Pearson correlations between matrix rows.
        self.user_similarity = self.train_matrix.T.corr(
            method="pearson",
            min_periods=min_common_ratings,
        )

    def predict_rating(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
        min_neighbors=3,
    ):
        """Predict one user's rating for one movie; return None if unsupported."""
        if target_user_id not in self.train_matrix.index:
            return None

        if movie_id not in self.train_matrix.columns:
            return None

        target_user_mean = self.user_means.loc[target_user_id]

        # Only users who rated this movie can contribute to its prediction.
        rated_users = self.train_matrix[movie_id].dropna()

        similarities = self.user_similarity.loc[target_user_id].drop(
            target_user_id
        )
        similarities = similarities[
            similarities.index.isin(rated_users.index)
        ]
        similarities = similarities[similarities > 0]

        neighbors = similarities.sort_values(ascending=False).head(
            number_of_neighbors
        )

        weighted_deviation_sum = 0.0
        similarity_sum = 0.0
        neighbor_count = 0

        for neighbor_id, similarity in neighbors.items():
            neighbor_rating = self.train_matrix.at[neighbor_id, movie_id]
            neighbor_mean = self.user_means.loc[neighbor_id]

            if pd.isna(neighbor_rating):
                continue

            weighted_deviation_sum += similarity * (
                neighbor_rating - neighbor_mean
            )
            similarity_sum += similarity
            neighbor_count += 1

        if neighbor_count < min_neighbors or similarity_sum == 0:
            return None

        prediction = target_user_mean + (
            weighted_deviation_sum / similarity_sum
        )

        # MovieLens ratings range from 0.5 to 5.0.
        return float(np.clip(prediction, 0.5, 5.0))

    def count_supporting_neighbors(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
    ):
        """Count the top positive-similarity neighbors who rated this movie."""
        if target_user_id not in self.train_matrix.index:
            return 0
        if movie_id not in self.train_matrix.columns:
            return 0

        rated_users = self.train_matrix[movie_id].dropna().index
        similarities = self.user_similarity.loc[target_user_id].drop(
            target_user_id
        )
        similarities = similarities[
            similarities.index.isin(rated_users)
        ]
        similarities = similarities[similarities > 0]

        return min(number_of_neighbors, len(similarities))
