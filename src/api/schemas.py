from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    model_loaded: bool
    num_users: int = Field(ge=0)
    num_movies: int = Field(ge=0)
    hybrid_weights: tuple[float, float, float]


class MovieRecommendation(BaseModel):
    movie_id: int
    title: str
    genres: str
    predicted_rating: float = Field(ge=0.5, le=5.0)
    supporting_neighbors: int = Field(ge=0)


class RecommendationResponse(BaseModel):
    user_id: int
    cold_start_user: bool
    count: int = Field(ge=0)
    recommendations: list[MovieRecommendation]


class RatingPredictionResponse(BaseModel):
    user_id: int
    movie_id: int
    title: str
    genres: str
    predicted_rating: float = Field(ge=0.5, le=5.0)
    supporting_neighbors: int = Field(ge=0)
    cold_start_user: bool
    cold_start_movie: bool