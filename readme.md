# Recos — 3-Way Hybrid Movie Recommendation System & FastAPI Service

**Recos** is an end-to-end, leak-free recommendation engine built from first principles on the MovieLens (`ml-latest-small`) dataset and served via a typed FastAPI microservice. It combines **Item-Based Collaborative Filtering**, **User-Based Collaborative Filtering**, and **TF-IDF Content-Based Filtering** to achieve **0.6408 warm MAE** (**0.6437 full test MAE**) and **0.8473 NDCG@10** across 20,168 held-out test ratings, with full cold-start support for both unseen movies and brand-new users.

---

## Architecture & Request Flow

```text
MovieLens Ratings & Movies (CSV)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                 Core ML Engine (src/)                    │
│  ├── Item-Based CF     (Mean-centered Pearson, β=25)     │
│  ├── User-Based CF     (Mean-centered Pearson, β=25)     │
│  └── Content-Based     (TF-IDF Genres + Blended Bias)    │
└───────────────────────────┬──────────────────────────────┘
                            │ Weighted Blend (0.60 / 0.20 / 0.20)
                            ▼
             models/hybrid_recommender.joblib
                            │ Loaded once via FastAPI lifespan
                            ▼
┌──────────────────────────────────────────────────────────┐
│               FastAPI Serving Layer (src/api/)           │
│  ├── GET /health                                         │
│  ├── GET /recommendations/{user_id}?limit=10             │
│  └── GET /predict?user_id=...&movie_id=...               │
└──────────────────────────────────────────────────────────┘
```

---

## Key Engineering Highlights

* **Zero-Leakage Evaluation Pipeline:** All user/item biases, similarity matrices, TF-IDF vectorizers, and damped movie means are fitted strictly on the 80% training split (`80,668` ratings) and evaluated against `20,168` unseen test ratings.
* **Similarity Shrinkage & Bayesian Damping:** Applies significance weighting ($\frac{n}{n + \beta}$ with $\beta = 25$) to prevent small-overlap correlations from dominating predictions, paired with Bayesian damped movie means to stabilize sparse items.
* **Dual Cold-Start Coverage:**
  * **Cold-Start Movies (`849 / 849` unseen test rows):** Scored via `.transform()` on genre TF-IDF vectors blended with user/global rating priors (`0.7100` MAE).
  * **Cold-Start Users (`user_id` with zero history):** Automatically detected in `recommend_movies()` and served top Bayesian-damped popular titles (`supporting_neighbors = 0`) without errors.
* **Production FastAPI Layer:** Enforces strict input/output contracts using Pydantic v2 (`src/api/schemas.py`), caches the serialized model artifact in `models/` via `@asynccontextmanager` lifespan hooks, and includes an automated `TestClient` regression suite (`tests/test_api.py`).

---

## Offline Benchmark Results

Evaluated on `ml-latest-small` (`100,836` ratings across `610` users and `9,742` movies; 80/20 split, `random_state=7`):

### 1. Rating Prediction Accuracy (MAE)

| Model | Warm MAE (19,319 rows) | Cold-Start Item MAE (849 rows) | Full Test MAE (20,168 rows) | Coverage |
| :--- | :---: | :---: | :---: | :---: |
| Global Mean Baseline | 0.8279 | — | — | 100.0% |
| Damped Movie Mean Baseline | 0.7279 | — | — | 95.8% |
| User-Based CF (`min_common=5, β=25`) | 0.6631 | — | — | 88.1% |
| Item-Based CF (`min_common=5, β=25`) | 0.6489 | — | — | 95.0% |
| Content-Based (TF-IDF + Blended Anchor) | 0.6845 | **0.7100** | 0.6856 | 100.0% |
| **3-Way Hybrid (`0.60 / 0.20 / 0.20`)** | **0.6408** | **0.7100** | **0.6437** | **100.0%** |

### 2. Top-K Ranking Quality (`user_margin = 0.25`, capped at `4.0`)

| Cutoff | Precision@K | Recall@K | NDCG@K |
| :--- | :---: | :---: | :---: |
| **Top-5 (`K = 5`)** | 0.7517 | 0.4865 | 0.8268 |
| **Top-10 (`K = 10`)** | 0.7068 | 0.6800 | **0.8473** |

---

## Project Structure

```text
RECOS/
├── data/                        # MovieLens ml-latest-small CSVs (ignored in Git)
├── models/                      # Cached hybrid_recommender.joblib (ignored in Git)
├── src/
│   ├── api/
│   │   ├── app.py               # FastAPI routes & lifespan joblib model caching
│   │   └── schemas.py           # Pydantic v2 request/response models
│   ├── collaborative_filtering.py
│   ├── content_based.py
│   ├── data_processing.py
│   ├── evaluation.py
│   ├── hybrid.py
│   ├── recommendation.py        # Top-N catalog ranking + cold-start user fallback
│   └── run_experiments.py       # Offline MAE & Top-K benchmark runner
├── tests/
│   └── test_api.py              # Automated FastAPI TestClient regression suite
└── README.md
```

---

## Setup & Usage

### 1. Install Dependencies
```bash
python -m venv recos_env
# Windows PowerShell:
.\recos_env\Scripts\Activate.ps1
pip install numpy pandas scikit-learn fastapi uvicorn joblib httpx
```

### 2. Run Offline Benchmarks
```bash
python src/run_experiments.py
```

### 3. Start the FastAPI Server
```bash
uvicorn src.api.app:app --reload
```
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`
* **Health Check:** `GET http://127.0.0.1:8000/health`
* **Top-N Recommendations:** `GET http://127.0.0.1:8000/recommendations/266?limit=5`
* **Single Rating Prediction:** `GET http://127.0.0.1:8000/predict?user_id=266&movie_id=1251`

### 4. Run Automated API Tests
```bash
python -m unittest discover -s tests -v
```

---

## Future Improvements

* **Two-Stage Candidate Generation:** Pre-filter unseen movies with fewer than `min_neighbors` ratings (and/or retrieve top-500 candidates via fast vectorized content/popularity scores) prior to running the 3-way hybrid re-ranker, reducing single-user recommendation latency from ~45s to ~1–2s with zero ranking loss.
* **Sparse Matrix Scaling (`scipy.sparse`):** Replace dense pandas pivot matrices with compressed sparse row (CSR) matrices to scale from `ml-latest-small` (100k ratings) to `ml-25m` (25M ratings).
* **Interactive Cold-Start Onboarding (`POST /recommendations/from-ratings`):** Accept 3–5 initial movie ratings from a brand-new user in a JSON request body to generate instant TF-IDF content recommendations on the fly.
* **Containerization:** Package the FastAPI service in a slim Python Docker image for one-command cloud deployment.