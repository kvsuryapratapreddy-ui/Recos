import pandas as pd
import numpy as np


def compute_damped_movie_means(train_ratings, damping=10.0):
    """
    Compute Bayesian/damped movie means shrunk toward the global mean.
    Formula: (sum_of_ratings + damping * global_mean) / (count + damping)
    """
    global_mean = train_ratings["rating"].mean()
    movie_stats = train_ratings.groupby("movieId")["rating"].agg(["sum", "count"])
    return (movie_stats["sum"] + damping * global_mean) / (
        movie_stats["count"] + damping
    )


def collect_eligible_predictions(model, train_ratings, test_ratings, damping=10.0):
    """
    Run CF predictions once on eligible test rows (known user and known movie)
    alongside baseline predictions so downstream metrics share one consistent pass.
    """
    global_mean = float(train_ratings["rating"].mean())
    damped_means = compute_damped_movie_means(train_ratings, damping=damping)

    known_users = set(model.train_matrix.index)
    known_movies = set(model.train_matrix.columns)

    records = []
    for row in test_ratings.itertuples(index=False):
        if row.userId not in known_users or row.movieId not in known_movies:
            continue

        cf_pred = model.predict_rating(row.userId, row.movieId)
        records.append(
            {
                "userId": row.userId,
                "movieId": row.movieId,
                "actual": float(row.rating),
                "cf_pred": cf_pred,
                "movie_mean_pred": float(model.movie_means.loc[row.movieId]),
                "damped_movie_pred": float(damped_means.loc[row.movieId]),
                "global_mean_pred": global_mean,
            }
        )

    return pd.DataFrame(records)


def evaluate_collaborative_filtering(model, train_ratings, test_ratings, predictions_df=None):
    """
    Evaluate CF only on test rows where both user and movie exist in training.
    Baseline MAE is calculated on exactly the same successful CF predictions.
    """
    if predictions_df is None:
        predictions_df = collect_eligible_predictions(model, train_ratings, test_ratings)

    eligible_count = len(predictions_df)
    if eligible_count == 0:
        return {
            "eligible": 0,
            "successful": 0,
            "unpredictable": 0,
            "coverage_percent": 0.0,
            "cf_mae": None,
            "global_baseline_mae_on_cf_cases": None,
        }

    successful_df = predictions_df.dropna(subset=["cf_pred"])
    successful_count = len(successful_df)
    unpredictable_count = eligible_count - successful_count

    if successful_count == 0:
        return {
            "eligible": eligible_count,
            "successful": 0,
            "unpredictable": unpredictable_count,
            "coverage_percent": 0.0,
            "cf_mae": None,
            "global_baseline_mae_on_cf_cases": None,
        }

    cf_mae = float((successful_df["actual"] - successful_df["cf_pred"]).abs().mean())
    baseline_mae = float(
        (successful_df["actual"] - successful_df["global_mean_pred"]).abs().mean()
    )

    return {
        "eligible": eligible_count,
        "successful": successful_count,
        "unpredictable": unpredictable_count,
        "coverage_percent": 100.0 * successful_count / eligible_count,
        "cf_mae": cf_mae,
        "global_baseline_mae_on_cf_cases": baseline_mae,
    }


def evaluate_movie_mean_baseline(model, train_ratings, test_ratings, predictions_df=None):
    """Compare raw movie-mean, damped movie-mean, and global-mean MAE on eligible test rows."""
    if predictions_df is None:
        predictions_df = collect_eligible_predictions(model, train_ratings, test_ratings)

    if predictions_df.empty:
        return {
            "eligible": 0,
            "movie_mean_mae": None,
            "damped_movie_mean_mae": None,
            "global_mean_mae": None,
        }

    return {
        "eligible": len(predictions_df),
        "movie_mean_mae": float(
            (predictions_df["actual"] - predictions_df["movie_mean_pred"]).abs().mean()
        ),
        "damped_movie_mean_mae": float(
            (predictions_df["actual"] - predictions_df["damped_movie_pred"]).abs().mean()
        ),
        "global_mean_mae": float(
            (predictions_df["actual"] - predictions_df["global_mean_pred"]).abs().mean()
        ),
    }


def evaluate_fallbacks(model, train_ratings, test_ratings, predictions_df=None):
    """Compare fallback errors only where CF cannot produce a prediction."""
    if predictions_df is None:
        predictions_df = collect_eligible_predictions(model, train_ratings, test_ratings)

    unpredicted_df = predictions_df[predictions_df["cf_pred"].isna()]
    if unpredicted_df.empty:
        return {
            "unpredicted": 0,
            "movie_mean_mae": None,
            "damped_movie_mean_mae": None,
            "global_mean_mae": None,
        }

    return {
        "unpredicted": len(unpredicted_df),
        "movie_mean_mae": float(
            (unpredicted_df["actual"] - unpredicted_df["movie_mean_pred"]).abs().mean()
        ),
        "damped_movie_mean_mae": float(
            (unpredicted_df["actual"] - unpredicted_df["damped_movie_pred"]).abs().mean()
        ),
        "global_mean_mae": float(
            (unpredicted_df["actual"] - unpredicted_df["global_mean_pred"]).abs().mean()
        ),
    }


def evaluate_hybrid_model(model, train_ratings, test_ratings, predictions_df=None):
    """Compare CF with global-mean fallback vs. CF with damped movie-mean fallback."""
    if predictions_df is None:
        predictions_df = collect_eligible_predictions(model, train_ratings, test_ratings)

    if predictions_df.empty:
        return {
            "eligible": 0,
            "hybrid_mae": None,
            "hybrid_damped_fallback_mae": None,
        }

    global_fallback_preds = predictions_df["cf_pred"].fillna(
        predictions_df["global_mean_pred"]
    )
    damped_fallback_preds = predictions_df["cf_pred"].fillna(
        predictions_df["damped_movie_pred"]
    )

    return {
        "eligible": len(predictions_df),
        "hybrid_mae": float(
            (predictions_df["actual"] - global_fallback_preds).abs().mean()
        ),
        "hybrid_damped_fallback_mae": float(
            (predictions_df["actual"] - damped_fallback_preds).abs().mean()
        ),
    }

def evaluate_top_n_ranking(
    model,
    test_ratings,
    k=10,
    relevance_threshold=4.0,
    train_ratings=None,
    user_margin=0.25,
):
    """
    Evaluate Top-K ranking quality (Precision@K, Recall@K, NDCG@K) using either
    a fixed relevance_threshold or a user-personalized threshold
    min(relevance_threshold, train_user_mean + user_margin).
    """
    precisions = []
    recalls = []
    ndcgs = []

    train_user_means = (
        train_ratings.groupby("userId")["rating"].mean()
        if train_ratings is not None
        else None
    )

    for user_id, user_df in test_ratings.groupby("userId"):
        if train_user_means is not None and user_id in train_user_means.index:
            user_threshold = min(
                relevance_threshold,
                float(train_user_means.loc[user_id]) + user_margin,
            )
        else:
            user_threshold = relevance_threshold

        relevant_items = set(
            user_df.loc[user_df["rating"] >= user_threshold, "movieId"]
        )
        if not relevant_items:
            continue

        scored = []
        for row in user_df.itertuples(index=False):
            pred = model.predict_rating(user_id, row.movieId)
            if pred is not None:
                scored.append((row.movieId, pred))

        if not scored:
            continue

        scored.sort(key=lambda x: x[1], reverse=True)
        top_k = scored[:k]

        hits = [1 if movie_id in relevant_items else 0 for movie_id, _ in top_k]
        num_hits = sum(hits)

        precisions.append(num_hits / len(top_k))
        recalls.append(num_hits / len(relevant_items))

        dcg = sum(rel / np.log2(rank + 1) for rank, rel in enumerate(hits, start=1))
        ideal_hits = min(len(relevant_items), len(top_k))
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        "evaluated_users": len(precisions),
        f"precision_at_{k}": float(np.mean(precisions)),
        f"recall_at_{k}": float(np.mean(recalls)),
        f"ndcg_at_{k}": float(np.mean(ndcgs)),
    }