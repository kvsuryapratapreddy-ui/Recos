import numpy as np


class HybridRecommender:
    """
    Weighted + switching hybrid recommender combining Item-Based CF,
    User-Based CF, and Content-Based Filtering.
    """

    def __init__(
        self,
        item_model,
        user_model,
        content_model,
        weights=(0.6, 0.2, 0.2),
    ):
        if len(weights) != 3 or any(w < 0 for w in weights) or sum(weights) <= 0:
            raise ValueError(
                "weights must be a 3-tuple of non-negative numbers with positive sum."
            )

        self.item_model = item_model
        self.user_model = user_model
        self.content_model = content_model
        self.weights = tuple(float(w) for w in weights)

        # Expose standard attributes expected by evaluation.py and recommendation.py
        self.train_matrix = item_model.train_matrix
        self.movie_means = item_model.movie_means

    def predict_rating(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
        min_neighbors=3,
    ):
        """Predict rating by weighted blending across all available sub-models."""
        predictions = (
            self.item_model.predict_rating(
                target_user_id,
                movie_id,
                number_of_neighbors=number_of_neighbors,
                min_neighbors=min_neighbors,
            ),
            self.user_model.predict_rating(
                target_user_id,
                movie_id,
                number_of_neighbors=number_of_neighbors,
                min_neighbors=min_neighbors,
            ),
            self.content_model.predict_rating(
                target_user_id,
                movie_id,
            ),
        )

        weighted_sum = 0.0
        active_weight = 0.0

        for pred, weight in zip(predictions, self.weights):
            if pred is not None and weight > 0:
                weighted_sum += weight * pred
                active_weight += weight

        if active_weight == 0.0:
            return None

        return float(np.clip(weighted_sum / active_weight, 0.5, 5.0))

    def count_supporting_neighbors(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
    ):
        """Return the maximum CF neighbor support across Item-CF and User-CF."""
        item_support = self.item_model.count_supporting_neighbors(
            target_user_id,
            movie_id,
            number_of_neighbors=number_of_neighbors,
        )
        user_support = self.user_model.count_supporting_neighbors(
            target_user_id,
            movie_id,
            number_of_neighbors=number_of_neighbors,
        )
        return max(item_support, user_support)