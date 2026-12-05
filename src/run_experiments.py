from data_processing import load_data, split_ratings
from collaborative_filtering import UserBasedCollaborativeFiltering
from evaluation import (
    evaluate_collaborative_filtering,
    evaluate_movie_mean_baseline,
    evaluate_fallbacks,
    evaluate_hybrid_model,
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

    model = UserBasedCollaborativeFiltering(
        train_ratings,
        min_common_ratings=5,
    )

    print_results(
        "Collaborative filtering evaluation",
        evaluate_collaborative_filtering(model, train_ratings, test_ratings),
    )
    print_results(
        "Movie-mean baseline evaluation",
        evaluate_movie_mean_baseline(model, train_ratings, test_ratings),
    )
    print_results(
        "Fallback evaluation",
        evaluate_fallbacks(model, train_ratings, test_ratings),
    )
    print_results(
        "Hybrid evaluation",
        evaluate_hybrid_model(model, train_ratings, test_ratings),
    )

    recommendations = recommend_movies(
        model=model,
        movies=movies,
        target_user_id=266,
        number_of_recommendations=10,
        number_of_neighbors=20,
        min_neighbors=3,
    )

    print("\nRecommendations for user 266")
    print(recommendations.to_string(index=False))


if __name__ == "__main__":
    main()
