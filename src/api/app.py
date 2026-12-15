from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Annotated

import joblib

from fastapi import FastAPI, HTTPException, Path as ApiPath, Query, Request
from fastapi.responses import RedirectResponse

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

PROJECT_ROOT = SRC_DIR.parent
MODEL_ARTIFACT_PATH = PROJECT_ROOT / "models" / "hybrid_recommender.joblib"

from data_processing import load_data
from collaborative_filtering import (
    UserBasedCollaborativeFiltering,
    ItemBasedCollaborativeFiltering,
)
from content_based import ContentBasedFiltering
from hybrid import HybridRecommender
from recommendation import recommend_movies
from api.schemas import (
    HealthResponse,
    MovieRecommendation,
    RatingPredictionResponse,
    RecommendationResponse,
)



def _build_and_save_bundle() -> dict:
    """Train the 3-way hybrid recommender and save the bundle to models/."""
    ratings, movies = load_data()

    user_model = UserBasedCollaborativeFiltering(
        ratings,
        min_common_ratings=5,
        shrinkage_beta=25.0,
        damping=10.0,
    )
    item_model = ItemBasedCollaborativeFiltering(
        ratings,
        min_common_users=5,
        shrinkage_beta=25.0,
        damping=5.0,
    )
    content_model = ContentBasedFiltering(
        ratings,
        movies,
        scale_factor=0.5,
        anchor_mode="blended",
        damping=7.0,
    )
    hybrid_model = HybridRecommender(
        item_model=item_model,
        user_model=user_model,
        content_model=content_model,
        weights=(0.60, 0.20, 0.20),
    )

    bundle = {
        "hybrid_model": hybrid_model,
        "movies": movies,
        "movie_lookup": movies.set_index("movieId")[["title", "genres"]].to_dict("index"),
        "damped_movie_means": content_model.damped_movie_means,
        "warm_movie_ids": set(hybrid_model.train_matrix.columns),
    }
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_ARTIFACT_PATH, compress=3)
    return bundle


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load cached hybrid bundle from disk, or train and cache it once at startup."""
    if MODEL_ARTIFACT_PATH.exists():
        bundle = joblib.load(MODEL_ARTIFACT_PATH)
    else:
        bundle = _build_and_save_bundle()

    app.state.hybrid_model = bundle["hybrid_model"]
    app.state.movies = bundle["movies"]
    app.state.movie_lookup = bundle["movie_lookup"]
    app.state.damped_movie_means = bundle["damped_movie_means"]
    app.state.warm_movie_ids = bundle["warm_movie_ids"]

    yield

    app.state.hybrid_model = None
    app.state.movies = None
    app.state.movie_lookup = {}


app = FastAPI(
    title="Recos Movie Recommendation API",
    description="3-Way Hybrid Recommender (Item-CF + User-CF + TF-IDF Content-Based)",
    version="1.0.0",
    lifespan=lifespan,
)

def _get_state(request: Request):
    model = getattr(request.app.state, "hybrid_model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Recommender model is not initialized.")
    return request.app.state

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    state = _get_state(request)
    model = state.hybrid_model
    return HealthResponse(
        status="ok",
        model_loaded=True,
        num_users=int(model.train_matrix.shape[0]),
        num_movies=len(state.movie_lookup),
        hybrid_weights=model.weights,
    )


@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def get_recommendations(
    request: Request,
    user_id: Annotated[int, ApiPath(ge=1, description="MovieLens userId")],
    limit: Annotated[int, Query(ge=1, le=50, description="Number of movies to return")] = 10,
    min_neighbors: Annotated[int, Query(ge=1, le=20)] = 3,
) -> RecommendationResponse:
    state = _get_state(request)
    model = state.hybrid_model
    cold_user = user_id not in model.train_matrix.index

    recs_df = recommend_movies(
        model=model,
        movies=state.movies,
        target_user_id=user_id,
        number_of_recommendations=limit,
        number_of_neighbors=20,
        min_neighbors=min_neighbors,
    )
    items = [
        MovieRecommendation(
            movie_id=int(row.movieId),
            title=row.title,
            genres=row.genres,
            predicted_rating=round(float(row.predicted_rating), 4),
            supporting_neighbors=int(row.supporting_neighbors),
        )
        for row in recs_df.itertuples(index=False)
    ]
    return RecommendationResponse(
        user_id=user_id,
        cold_start_user=cold_user,
        count=len(items),
        recommendations=items,
    )

@app.get("/predict", response_model=RatingPredictionResponse)
def predict_single_rating(
    request: Request,
    user_id: Annotated[int, Query(ge=1, description="MovieLens userId")],
    movie_id: Annotated[int, Query(ge=1, description="MovieLens movieId")],
) -> RatingPredictionResponse:
    state = _get_state(request)
    model = state.hybrid_model

    if movie_id not in state.movie_lookup:
        raise HTTPException(status_code=404, detail=f"movieId={movie_id} not found in catalog.")

    movie_info = state.movie_lookup[movie_id]
    cold_user = user_id not in model.train_matrix.index
    cold_movie = movie_id not in state.warm_movie_ids

    if cold_user:
        fallback_score = float(
            state.damped_movie_means.get(movie_id, model.content_model.global_mean)
        )
        return RatingPredictionResponse(
            user_id=user_id,
            movie_id=movie_id,
            title=movie_info["title"],
            genres=movie_info["genres"],
            predicted_rating=round(fallback_score, 4),
            supporting_neighbors=0,
            cold_start_user=True,
            cold_start_movie=cold_movie,
        )

    pred = model.predict_rating(user_id, movie_id)
    if pred is None:
        raise HTTPException(status_code=422, detail="Unable to score user-movie pair.")

    support = model.count_supporting_neighbors(user_id, movie_id)
    return RatingPredictionResponse(
        user_id=user_id,
        movie_id=movie_id,
        title=movie_info["title"],
        genres=movie_info["genres"],
        predicted_rating=round(float(pred), 4),
        supporting_neighbors=int(support),
        cold_start_user=False,
        cold_start_movie=cold_movie,
    )