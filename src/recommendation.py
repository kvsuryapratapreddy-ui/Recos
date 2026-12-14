import pandas as pd


def recommend_movies(
    model,
    movies,
    target_user_id,
    number_of_recommendations=10,
    number_of_neighbors=20,
    min_neighbors=3,
):
    """
    Recommend unrated movies for a user.

    Returns a DataFrame sorted by predicted rating, with the number of
    supporting neighbors shown for each recommendation.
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

    predictions = []

    for movie_id in unrated_movie_ids:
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
