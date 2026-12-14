import unittest
from fastapi.testclient import TestClient

from src.api.app import app


class TestRecosAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Start TestClient once so FastAPI's lifespan loads the model once for all tests
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        # Clean up app.state after all test methods finish
        cls._client_cm.__exit__(None, None, None)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["hybrid_weights"], [0.6, 0.2, 0.2])

    def test_warm_user_recommendations(self):
        response = self.client.get("/recommendations/266?limit=5")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["user_id"], 266)
        self.assertFalse(data["cold_start_user"])
        self.assertEqual(data["count"], 5)

        ratings = [movie["predicted_rating"] for movie in data["recommendations"]]
        self.assertEqual(ratings, sorted(ratings, reverse=True))


    def test_cold_start_user_fallback(self):
        response = self.client.get("/recommendations/999999?limit=3")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["user_id"], 999999)
        self.assertTrue(data["cold_start_user"])
        self.assertEqual(data["count"], 3)
        # Cold-start recommendations must come from damped crowd means (0 neighbors)
        self.assertTrue(all(movie["supporting_neighbors"] == 0 for movie in data["recommendations"]))

    def test_predict_and_validation_errors(self):
        # 1. Valid prediction for a known user and movie -> 200 OK
        ok_res = self.client.get("/predict?user_id=266&movie_id=1251")
        self.assertEqual(ok_res.status_code, 200)
        self.assertEqual(ok_res.json()["movie_id"], 1251)

        # 2. Unknown movieId -> 404 Not Found
        not_found_res = self.client.get("/predict?user_id=266&movie_id=99999999")
        self.assertEqual(not_found_res.status_code, 404)

        # 3. Invalid parameters (limit > 50 or user_id = 0) -> 422 Unprocessable Entity
        self.assertEqual(self.client.get("/recommendations/266?limit=100").status_code, 422)
        self.assertEqual(self.client.get("/recommendations/0").status_code, 422)