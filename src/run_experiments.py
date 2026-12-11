from data_processing import load_data, split_ratings
from collaborative_filtering import (
    UserBasedCollaborativeFiltering,
    ItemBasedCollaborativeFiltering,
)
from content_based import ContentBasedFiltering
from hybrid import HybridRecommender
from evaluation import (
    collect_eligible_predictions,
    evaluate_collaborative_filtering,
    evaluate_movie_mean_baseline,
    evaluate_hybrid_model,
    evaluate_top_n_ranking,
)
from recommendation import recommend_movies


def print_results(title, results):
    print(f"\n{title}")
    for name, value in results.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")


def main():
    ratings, movies = load_data()
    train_ratings, test_ratings = split_ratings(
        ratings,
        test_size=0.2,
        random_state=7,
    )

    user_model = UserBasedCollaborativeFiltering(
        train_ratings,
        min_common_ratings=5,
        shrinkage_beta=25.0,
        damping=10.0,
    )
    user_predictions_df = collect_eligible_predictions(
        user_model,
        train_ratings,
        test_ratings,
    )

    print_results(
        "Movie-mean baseline evaluation",
        evaluate_movie_mean_baseline(
            user_model, train_ratings, test_ratings, predictions_df=user_predictions_df
        ),
    )
    print_results(
        "User-based CF hybrid evaluation",
        evaluate_hybrid_model(
            user_model, train_ratings, test_ratings, predictions_df=user_predictions_df
        ),
    )

    item_model = ItemBasedCollaborativeFiltering(
        train_ratings,
        min_common_users=5,
        shrinkage_beta=25.0,
        damping=5.0,
    )
    item_predictions_df = collect_eligible_predictions(
        item_model,
        train_ratings,
        test_ratings,
    )

    print_results(
        "Item-based CF hybrid evaluation",
        evaluate_hybrid_model(
            item_model, train_ratings, test_ratings, predictions_df=item_predictions_df
        ),
    )

    content_model = ContentBasedFiltering(
        train_ratings,
        movies,
        scale_factor=0.5,
        anchor_mode="blended",
        damping=7.0,
    )
    content_predictions_df = collect_eligible_predictions(
        content_model,
        train_ratings,
        test_ratings,
    )

    print_results(
        "Content-based evaluation",
        evaluate_collaborative_filtering(
            content_model,
            train_ratings,
            test_ratings,
            predictions_df=content_predictions_df,
        ),
    )

    hybrid_model = HybridRecommender(
        item_model=item_model,
        user_model=user_model,
        content_model=content_model,
        weights=(0.60, 0.20, 0.20),
    )
    hybrid_predictions_df = collect_eligible_predictions(
        hybrid_model,
        train_ratings,
        test_ratings,
    )

    for k in (5, 10):
        print_results(
            f"Final 3-way Hybrid Top-{k} ranking evaluation",
            evaluate_top_n_ranking(
                hybrid_model,
                test_ratings,
                k=k,
                relevance_threshold=4.0,
                train_ratings=train_ratings,
                user_margin=0.25,
            ),
        )
    recommendations = recommend_movies(
        model=hybrid_model,
        movies=movies,
        target_user_id=266,
        number_of_recommendations=10,
        number_of_neighbors=20,
        min_neighbors=3,
    )

    print("\nHybrid recommendations for user 266")
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()