from data_processing import load_data, build_user_movie_matrix


def main():
    ratings, movies = load_data()
    user_movie_matrix = build_user_movie_matrix(ratings)

    print("Ratings shape:", ratings.shape)
    print("Movies shape:", movies.shape)
    print("Users:", ratings["userId"].nunique())
    print("Movies with ratings:", ratings["movieId"].nunique())
    print("User-movie matrix shape:", user_movie_matrix.shape)
    print("Missing-value percentage:",
          round(user_movie_matrix.isna().mean().mean() * 100, 2))


if __name__ == "__main__":
    main()
