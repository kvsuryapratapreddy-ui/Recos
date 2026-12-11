import numpy as np
import pandas as pd


class UserBasedCollaborativeFiltering:
    """
    Mean-centered, user-based collaborative filtering using Pearson
    correlation between users with optional similarity shrinkage and
    Bayesian user-mean damping.
    """

    def __init__(
        self,
        train_ratings,
        min_common_ratings=5,
        shrinkage_beta=25.0,
        damping=10.0,
    ):
        self.train_ratings = train_ratings.copy()
        self.min_common_ratings = min_common_ratings
        self.shrinkage_beta = shrinkage_beta
        self.damping = damping

        self.train_matrix = self.train_ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating",
        )
        self.raw_user_means = self.train_matrix.mean(axis=1)
        self.movie_means = self.train_ratings.groupby("movieId")["rating"].mean()

        if damping > 0:
            global_mean = float(self.train_ratings["rating"].mean())
            user_stats = self.train_ratings.groupby("userId")["rating"].agg(
                ["sum", "count"]
            )
            self.user_means = (
                user_stats["sum"] + damping * global_mean
            ) / (user_stats["count"] + damping)
        else:
            self.user_means = self.raw_user_means

        # Columns must be users for .corr(), so transpose first.
        raw_similarity = self.train_matrix.T.corr(
            method="pearson",
            min_periods=min_common_ratings,
        )

        if shrinkage_beta > 0:
            rated_mask = self.train_matrix.notna().astype(float)
            common_counts = rated_mask.dot(rated_mask.T)
            shrinkage_weight = common_counts / (common_counts + shrinkage_beta)
            self.user_similarity = raw_similarity * shrinkage_weight
        else:
            self.user_similarity = raw_similarity

    def _get_top_neighbors(self, target_user_id, movie_id, number_of_neighbors=20):
        """Return top-k positively correlated users who rated movie_id."""
        if target_user_id not in self.train_matrix.index:
            return pd.Series(dtype=float)
        if movie_id not in self.train_matrix.columns:
            return pd.Series(dtype=float)

        rated_users = self.train_matrix[movie_id].dropna().index
        similarities = self.user_similarity.loc[target_user_id].drop(target_user_id)
        similarities = similarities[similarities.index.isin(rated_users)]
        similarities = similarities[similarities > 0]

        return similarities.sort_values(ascending=False).head(number_of_neighbors)

    def predict_rating(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
        min_neighbors=3,
    ):
        """Predict one user's rating for one movie; return None if unsupported."""
        neighbors = self._get_top_neighbors(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )

        if len(neighbors) < min_neighbors:
            return None

        target_user_mean = self.user_means.loc[target_user_id]
        neighbor_ratings = self.train_matrix.loc[neighbors.index, movie_id]
        neighbor_means = self.user_means.loc[neighbors.index]

        deviations = neighbor_ratings - neighbor_means
        similarity_sum = float(neighbors.sum())

        if similarity_sum == 0:
            return None

        weighted_deviation_sum = float((neighbors * deviations).sum())
        prediction = target_user_mean + (weighted_deviation_sum / similarity_sum)

        return float(np.clip(prediction, 0.5, 5.0))

    def count_supporting_neighbors(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
    ):
        """Count the top positive-similarity neighbors who rated this movie."""
        neighbors = self._get_top_neighbors(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )
        return len(neighbors)


class ItemBasedCollaborativeFiltering:
    """
    Mean-centered, item-based collaborative filtering using Pearson
    correlation between movies with optional similarity shrinkage and
    Bayesian movie-mean damping.
    """

    def __init__(
        self,
        train_ratings,
        min_common_users=5,
        shrinkage_beta=25.0,
        damping=5.0,
    ):
        self.train_ratings = train_ratings.copy()
        self.min_common_users = min_common_users
        self.shrinkage_beta = shrinkage_beta
        self.damping = damping

        self.train_matrix = self.train_ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating",
        )
        self.user_means = self.train_matrix.mean(axis=1)
        self.movie_means = self.train_ratings.groupby("movieId")["rating"].mean()

        if damping > 0:
            global_mean = float(self.train_ratings["rating"].mean())
            movie_stats = self.train_ratings.groupby("movieId")["rating"].agg(
                ["sum", "count"]
            )
            self.item_baseline_means = (
                movie_stats["sum"] + damping * global_mean
            ) / (movie_stats["count"] + damping)
        else:
            self.item_baseline_means = self.movie_means

        # Columns are already movies, so .corr() computes item-item Pearson similarity.
        raw_similarity = self.train_matrix.corr(
            method="pearson",
            min_periods=min_common_users,
        )

        if shrinkage_beta > 0:
            rated_mask = self.train_matrix.notna().astype(float)
            common_counts = rated_mask.T.dot(rated_mask)
            shrinkage_weight = common_counts / (common_counts + shrinkage_beta)
            self.item_similarity = raw_similarity * shrinkage_weight
        else:
            self.item_similarity = raw_similarity

    def _get_top_similar_items(self, target_user_id, movie_id, number_of_neighbors=20):
        """Return top-k positively correlated movies already rated by target_user_id."""
        if target_user_id not in self.train_matrix.index:
            return pd.Series(dtype=float)
        if movie_id not in self.train_matrix.columns:
            return pd.Series(dtype=float)

        user_rated_movies = self.train_matrix.loc[target_user_id].dropna().index
        similarities = self.item_similarity.loc[movie_id].drop(movie_id)
        similarities = similarities[similarities.index.isin(user_rated_movies)]
        similarities = similarities[similarities > 0]

        return similarities.sort_values(ascending=False).head(number_of_neighbors)

    def predict_rating(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
        min_neighbors=3,
    ):
        """Predict one user's rating for one movie using similar items they rated."""
        similar_items = self._get_top_similar_items(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )

        if len(similar_items) < min_neighbors:
            return None

        target_movie_mean = self.item_baseline_means.loc[movie_id]
        user_item_ratings = self.train_matrix.loc[target_user_id, similar_items.index]
        similar_item_means = self.item_baseline_means.loc[similar_items.index]

        deviations = user_item_ratings - similar_item_means
        similarity_sum = float(similar_items.sum())

        if similarity_sum == 0:
            return None

        weighted_deviation_sum = float((similar_items * deviations).sum())
        prediction = target_movie_mean + (weighted_deviation_sum / similarity_sum)

        return float(np.clip(prediction, 0.5, 5.0))

    def count_supporting_neighbors(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
    ):
        """Count the top positively similar movies rated by target_user_id."""
        similar_items = self._get_top_similar_items(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )
        return len(similar_items)