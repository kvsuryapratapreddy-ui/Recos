def evaluate_collaborative_filtering(model, train_ratings, test_ratings):
    """
    Evaluate CF only on test rows where both user and movie exist in training.
    Baseline MAE is calculated on exactly the same successful CF predictions.
    """
    successful = []
    eligible_count = 0
    unpredictable_count = 0

    for row in test_ratings.itertuples(index=False):
        user_id = row.userId
        movie_id = row.movieId
        actual = row.rating

        if user_id not in model.train_matrix.index:
            continue
        if movie_id not in model.train_matrix.columns:
            continue

        eligible_count += 1
        predicted = model.predict_rating(user_id, movie_id)

        if predicted is None:
            unpredictable_count += 1
            continue

        successful.append((actual, predicted))

    if not successful:
        return {
            "eligible": eligible_count,
            "successful": 0,
            "unpredictable": unpredictable_count,
            "coverage_percent": 0.0,
            "cf_mae": None,
            "global_baseline_mae_on_cf_cases": None,
        }

    global_mean = train_ratings["rating"].mean()
    cf_errors = [abs(actual - predicted) for actual, predicted in successful]
    baseline_errors = [
        abs(actual - global_mean) for actual, _ in successful
    ]

    return {
        "eligible": eligible_count,
        "successful": len(successful),
        "unpredictable": unpredictable_count,
        "coverage_percent": 100 * len(successful) / eligible_count,
        "cf_mae": sum(cf_errors) / len(cf_errors),
        "global_baseline_mae_on_cf_cases": (
            sum(baseline_errors) / len(baseline_errors)
        ),
    }


def evaluate_movie_mean_baseline(model, train_ratings, test_ratings):
    """Compare movie-mean and global-mean MAE on eligible test rows."""
    global_mean = train_ratings["rating"].mean()
    movie_errors = []
    global_errors = []

    for row in test_ratings.itertuples(index=False):
        if row.userId not in model.train_matrix.index:
            continue
        if row.movieId not in model.train_matrix.columns:
            continue

        movie_prediction = model.movie_means.loc[row.movieId]
        movie_errors.append(abs(row.rating - movie_prediction))
        global_errors.append(abs(row.rating - global_mean))

    if not movie_errors:
        return {"eligible": 0, "movie_mean_mae": None, "global_mean_mae": None}

    return {
        "eligible": len(movie_errors),
        "movie_mean_mae": sum(movie_errors) / len(movie_errors),
        "global_mean_mae": sum(global_errors) / len(global_errors),
    }


def evaluate_fallbacks(model, train_ratings, test_ratings):
    """Compare fallback errors only where CF cannot produce a prediction."""
    global_mean = train_ratings["rating"].mean()
    movie_errors = []
    global_errors = []

    for row in test_ratings.itertuples(index=False):
        if row.userId not in model.train_matrix.index:
            continue
        if row.movieId not in model.train_matrix.columns:
            continue

        prediction = model.predict_rating(row.userId, row.movieId)
        if prediction is not None:
            continue

        movie_prediction = model.movie_means.loc[row.movieId]
        movie_errors.append(abs(row.rating - movie_prediction))
        global_errors.append(abs(row.rating - global_mean))

    if not movie_errors:
        return {
            "unpredicted": 0,
            "movie_mean_mae": None,
            "global_mean_mae": None,
        }

    return {
        "unpredicted": len(movie_errors),
        "movie_mean_mae": sum(movie_errors) / len(movie_errors),
        "global_mean_mae": sum(global_errors) / len(global_errors),
    }


def evaluate_hybrid_model(model, train_ratings, test_ratings):
    """Use CF when possible and global mean otherwise."""
    global_mean = train_ratings["rating"].mean()
    errors = []
    eligible_count = 0

    for row in test_ratings.itertuples(index=False):
        if row.userId not in model.train_matrix.index:
            continue
        if row.movieId not in model.train_matrix.columns:
            continue

        eligible_count += 1
        prediction = model.predict_rating(row.userId, row.movieId)

        if prediction is None:
            prediction = global_mean

        errors.append(abs(row.rating - prediction))

    return {
        "eligible": eligible_count,
        "hybrid_mae": sum(errors) / len(errors) if errors else None,
    }
