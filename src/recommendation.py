import pandas as pd


def recommend_movies(
    model,
    movies,
    target_user_id,
    number_of_recommendations=10,
    number_of_neighbors=20,
    min_neighbors=3,
    candidate_pool_size=500,
):
    """
    Two-stage hybrid recommender:
      Stage 1: Fast vectorized filtering & candidate retrieval.
      Stage 2: Full 3-way hybrid re-ranking on top candidates.
    """
    # Handle brand-new (cold-start) users who have zero ratings in train_matrix
    if target_user_id not in model.train_matrix.index:
        damped_means = model.content_model.damped_movie_means
        top_movies = damped_means.sort_values(ascending=False).head(number_of_recommendations)

        cold_df = pd.DataFrame({
            "movieId": top_movies.index,
            "predicted_rating": top_movies.values,
            "supporting_neighbors": 0,
        })
        return cold_df.merge(movies, on="movieId", how="left")[
            ["movieId", "title", "genres", "predicted_rating", "supporting_neighbors"]
        ]

    user_ratings = model.train_matrix.loc[target_user_id]
    unrated_movie_ids = user_ratings[user_ratings.isna()].index

    # Stage 1A: Exact lossless filter — movies with < min_neighbors total ratings
    # can never satisfy min_neighbors supporting neighbors.
    rating_counts = model.train_matrix[unrated_movie_ids].notna().sum(axis=0)
    eligible_movie_ids = rating_counts[rating_counts >= min_neighbors].index

    # Stage 1B: Fast candidate pool selection using precomputed Bayesian-damped scores
    if candidate_pool_size is not None and len(eligible_movie_ids) > candidate_pool_size:
        candidate_scores = (
            model.content_model.damped_movie_means
            .reindex(eligible_movie_ids)
            .fillna(0.0)
        )
        candidate_movie_ids = (
            candidate_scores
            .sort_values(ascending=False)
            .head(candidate_pool_size)
            .index
        )
    else:
        candidate_movie_ids = eligible_movie_ids

    # Stage 2: Full 3-way hybrid re-ranking on the candidate pool
    predictions = []

    for movie_id in candidate_movie_ids:
        predicted_rating = model.predict_rating(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
            min_neighbors=min_neighbors,
        )

        if predicted_rating is None:
            continue

        support = model.count_supporting_neighbors(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )

        predictions.append((movie_id, predicted_rating, support))

    prediction_df = pd.DataFrame(
        predictions,
        columns=["movieId", "predicted_rating", "supporting_neighbors"],
    )

    if prediction_df.empty:
        return prediction_df

    prediction_df = prediction_df.sort_values(
        "predicted_rating",
        ascending=False,
    ).head(number_of_recommendations)

    recommendations = prediction_df.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left",
    )

    return recommendations[
        ["movieId", "title", "genres", "predicted_rating", "supporting_neighbors"]
    ]