import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedFiltering:
    """
    Content-based recommender using TF-IDF genre vectors, mean-centered
    user preference profiles, and configurable rating anchors.
    """

    def __init__(
        self,
        train_ratings,
        movies,
        scale_factor=0.5,
        anchor_mode='blended',
        damping=7.0,
    ):
        if anchor_mode not in {"user_mean", "damped_movie_mean", "blended"}:
            raise ValueError(
                "anchor_mode must be 'user_mean', 'damped_movie_mean', or 'blended'"
            )

        self.train_ratings = train_ratings.copy()
        self.scale_factor = scale_factor
        self.anchor_mode = anchor_mode
        self.damping = damping

        self.train_matrix = self.train_ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating",
        )
        self.global_mean = float(self.train_ratings["rating"].mean())
        self.raw_user_means = self.train_matrix.mean(axis=1)
        self.movie_means = self.train_ratings.groupby("movieId")["rating"].mean()

        # Bayesian damped user and movie means
        user_stats = self.train_ratings.groupby("userId")["rating"].agg(["sum", "count"])
        self.damped_user_means = (
            user_stats["sum"] + damping * self.global_mean
        ) / (user_stats["count"] + damping)

        movie_stats = self.train_ratings.groupby("movieId")["rating"].agg(["sum", "count"])
        self.damped_movie_means = (
            movie_stats["sum"] + damping * self.global_mean
        ) / (movie_stats["count"] + damping)

        # Fit strictly on movies present in training data (zero test leakage).
        train_movie_ids = set(self.train_matrix.columns)
        self.movies = (
            movies[movies["movieId"].isin(train_movie_ids)]
            .copy()
            .reset_index(drop=True)
        )

        # Save cleaned genres for ALL movies (for cold-start .transform),
        # while fitting TfidfVectorizer strictly on training movies.
        all_movies = movies.copy()
        all_movies["clean_genres"] = (
            all_movies["genres"]
            .fillna("")
            .str.replace("(no genres listed)", "", regex=False)
            .str.replace("-", "", regex=False)
            .str.replace("|", " ", regex=False)
        )
        self.all_movie_clean_genres = dict(
            zip(all_movies["movieId"], all_movies["clean_genres"])
        )

        train_movie_ids = set(self.train_matrix.columns)
        self.movies = (
            all_movies[all_movies["movieId"].isin(train_movie_ids)]
            .copy()
            .reset_index(drop=True)
        )

        self.vectorizer = TfidfVectorizer()
        self.item_features = self.vectorizer.fit_transform(self.movies["clean_genres"])

        self.movie_id_to_idx = {
            movie_id: idx
            for idx, movie_id in enumerate(self.movies["movieId"])
        }

        self.user_profiles = self._build_user_profiles()

    def _build_user_profiles(self):
        """Build a mean-centered TF-IDF taste vector for each training user."""
        profiles = {}

        for user_id, user_rows in self.train_ratings.groupby("userId"):
            user_mean = self.raw_user_means.loc[user_id]
            weights = (user_rows["rating"] - user_mean).to_numpy()

            valid_mask = user_rows["movieId"].isin(self.movie_id_to_idx)
            valid_movie_ids = user_rows.loc[valid_mask, "movieId"]
            weights = weights[valid_mask.to_numpy()]

            if len(valid_movie_ids) == 0:
                continue

            indices = [self.movie_id_to_idx[mid] for mid in valid_movie_ids]
            movie_vectors = self.item_features[indices].toarray()

            profile = np.dot(weights, movie_vectors)
            norm = np.linalg.norm(profile)

            if norm > 0:
                profile = profile / norm

            profiles[user_id] = profile

        return profiles

    def _get_movie_vector(self, movie_id):
        """Return (feature_vector, is_cold_item) for warm or cold-start movies."""
        if movie_id in self.movie_id_to_idx:
            return self.item_features[self.movie_id_to_idx[movie_id]], False
        if movie_id in self.all_movie_clean_genres:
            cold_vec = self.vectorizer.transform([self.all_movie_clean_genres[movie_id]])
            return cold_vec, True
        return None, True

    def _get_anchor_rating(self, target_user_id, movie_id, is_cold_item=False):
        """Compute baseline anchor rating for warm or cold-start items."""
        if is_cold_item:
            if self.anchor_mode == "damped_movie_mean":
                return self.global_mean
            return float(self.damped_user_means.loc[target_user_id])

        if self.anchor_mode == "user_mean":
            return float(self.damped_user_means.loc[target_user_id])
        if self.anchor_mode == "damped_movie_mean":
            return float(self.damped_movie_means.loc[movie_id])
        return float(
            self.damped_user_means.loc[target_user_id]
            + self.damped_movie_means.loc[movie_id]
            - self.global_mean
        )

    def predict_rating(self, target_user_id, movie_id):
        """Predict rating for both warm-start and cold-start movies."""
        if target_user_id not in self.user_profiles:
            return None

        movie_vec, is_cold_item = self._get_movie_vector(movie_id)
        if movie_vec is None:
            return None

        user_vec = self.user_profiles[target_user_id].reshape(1, -1)
        sim = float(cosine_similarity(user_vec, movie_vec)[0, 0])
        base_rating = self._get_anchor_rating(target_user_id, movie_id, is_cold_item)
        prediction = base_rating + (self.scale_factor * sim)

        return float(np.clip(prediction, 0.5, 5.0))

    def count_supporting_neighbors(self, target_user_id, movie_id):
        """Count training movies rated by target_user_id that share genre overlap."""
        if target_user_id not in self.train_matrix.index:
            return 0
        target_vec, _ = self._get_movie_vector(movie_id)
        if target_vec is None:
            return 0

        rated_movie_ids = self.train_matrix.loc[target_user_id].dropna().index
        valid_ids = [mid for mid in rated_movie_ids if mid in self.movie_id_to_idx]
        if not valid_ids:
            return 0

        target_vec = self.item_features[self.movie_id_to_idx[movie_id]]
        rated_vecs = self.item_features[[self.movie_id_to_idx[mid] for mid in valid_ids]]
        sims = cosine_similarity(target_vec, rated_vecs).ravel()

        return int((sims > 0).sum())