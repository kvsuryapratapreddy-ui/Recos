# Recos — 3-Way Hybrid Movie Recommendation API

**Recos** is a production-ready movie recommendation engine and REST API built with **FastAPI**, **NumPy**, **Pandas**, **scikit-learn**, and **SciPy**. It combines Item-Based Collaborative Filtering, User-Based Collaborative Filtering, and TF-IDF Content-Based Filtering into a weighted 3-way hybrid recommender trained on the **MovieLens (`ml-latest-small`)** dataset (`610` users, `9,742` movies).

### Live API
* **Interactive Swagger UI:** [https://recos-jf1y.onrender.com](https://recos-jf1y.onrender.com) *(redirects automatically to `/docs`)*
* **Health Check:** [https://recos-jf1y.onrender.com/health](https://recos-jf1y.onrender.com/health)

> **Note:** Hosted on Render's free tier. Services spin down after 15 minutes of inactivity, so the first request after an idle period may take ~50–60 seconds to wake up.

---

## Key Engineering Highlights

* **99% Memory Reduction via `scipy.sparse.csr_matrix`:**
  Replaced the dense `9,724 × 9,724` `float64` item-item similarity matrix (**721.5 MB** in RAM) with chunked, mean-centered Pearson correlation stored as a Top-100 `float32` Compressed Sparse Row (CSR) matrix (**~7 MB** in RAM). This eliminated out-of-memory crashes and enabled clean deployment inside Render's 512 MB free-tier container.
* **Two-Stage Candidate Pre-Filtering (7.4x Speedup):**
  Implemented a two-stage recommendation pipeline (`candidate_pool_size=500`) that pre-filters unrated catalog items using Bayesian-damped baselines before running full 3-way hybrid scoring—cutting single-user inference latency from **39.71s** down to **5.36s** while preserving ranking quality.
* **Fast Startup & Regression Testing:**
  Pre-builds and caches the trained sparse model bundle via `joblib` during deployment, cutting the full automated `TestClient` regression test suite runtime from **46.8s** down to **2.46s**.
* **Cold-Start Resilience:**
  Gracefully handles unseen users (`cold_start_user: true`) and sparse rating histories using Bayesian-damped movie popularity fallbacks and content-based signals.

---

## System Architecture

Recos blends three complementary models using tuned hybrid weights **`(0.60, 0.20, 0.20)`**:

1. **Item-Based Collaborative Filtering (`0.60` weight):**
   Chunked `float32` mean-centered Pearson correlation with co-rater shrinkage ($\beta = 25.0$), minimum co-rater threshold (`min_common_users = 5`), Bayesian item-mean damping (`damping = 5.0`), and Top-100 sparse CSR storage.
2. **User-Based Collaborative Filtering (`0.20` weight):**
   Mean-centered Pearson correlation between users with similarity shrinkage ($\beta = 25.0$), `min_common_ratings = 5`, and Bayesian user-mean damping (`damping = 10.0`).
3. **Content-Based Filtering (`0.20` weight):**
   TF-IDF genre/metadata similarity with blended user-profile anchoring (`scale_factor = 0.5`, `damping = 7.0`) achieving 100% catalog coverage.

---

## Offline Evaluation & Benchmarks

Evaluated on an 80/20 train/test split (`19,319` eligible test ratings across `596` evaluated users).

### Rating Prediction Accuracy (MAE)

| Model | Eligible Ratings | MAE |
| :--- | :---: | :---: |
| Global Mean Baseline | 19,319 | `0.8279` |
| Movie Mean Baseline | 19,319 | `0.7519` |
| Damped Movie Mean Baseline | 19,319 | `0.7497` |
| User-Based CF (Damped Fallback) | 19,319 | `0.6778` |
| Item-Based CF — Sparse CSR (Damped Fallback) | 19,319 | `0.6743` |
| Content-Based Filtering (100% Coverage) | 19,319 | `0.6605` |

### 3-Way Hybrid Ranking Metrics (Top-K)

| Metric | Dense `float64` (`721.5 MB`) | Sparse CSR `float32` (`~7 MB`) |
| :--- | :---: | :---: |
| **Precision@5** | `0.7517` | **`0.7544`** |
| **Recall@5** | `0.4865` | **`0.4877`** |
| **NDCG@5** | `0.8268` | **`0.8276`** |
| **Precision@10** | `0.7068` | `0.7059` |
| **Recall@10** | `0.6800` | `0.6786` |
| **NDCG@10** | `0.8473` | `0.8450` |

### Production Performance Gains

| Optimization | Before | After | Improvement |
| :--- | :---: | :---: | :---: |
| Item Similarity Matrix RAM | `721.5 MB` | `~7.0 MB` | **~99% reduction** |
| Single-User Recommendation Latency | `39.71 s` | `5.36 s` | **7.4x faster** |
| Full `TestClient` Suite Runtime | `46.80 s` | `2.46 s` | **19x faster** |

---

## API Endpoints

### `GET /health`
Returns service status, model load state, catalog dimensions, and active hybrid weights.

```json
{
  "status": "ok",
  "model_loaded": true,
  "num_users": 610,
  "num_movies": 9742,
  "hybrid_weights": [0.6, 0.2, 0.2]
}
```

### `GET /recommendations/{user_id}`
Returns personalized Top-N movie recommendations for an existing user, or Bayesian-damped cold-start recommendations for an unseen `user_id`.

**Example (Warm User `266`):**
```bash
curl https://recos-jf1y.onrender.com/recommendations/266
```

**Example (Cold-Start User `999999`):**
```bash
curl https://recos-jf1y.onrender.com/recommendations/999999
```

---

## Local Setup & Usage

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/kvsuryapratapreddy-ui/Recos.git
cd RECOS
python -m venv recos_env
# Windows (PowerShell):
.\recos_env\Scripts\Activate.ps1
# macOS / Linux:
# source recos_env/bin/activate

pip install -r requirements.txt
```

### 2. Run the FastAPI Server Locally
```bash
uvicorn src.api.app:app --reload
```
Open `http://127.0.0.1:8000` in your browser to access the interactive Swagger UI.

### 3. Run Offline Experiments
```bash
python src/run_experiments.py
```

### 4. Run Automated Regression Tests
```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
RECOS/
├── data/                         # MovieLens ml-latest-small (ratings.csv, movies.csv)
├── models/                       # Cached joblib model bundle (gitignored)
├── src/
│   ├── api/
│   │   └── app.py                # FastAPI application, lifespan caching & routes
│   ├── collaborative_filtering.py # User-CF & chunked Top-K CSR Item-CF
│   ├── content_based.py          # TF-IDF content-based recommender
│   ├── data_processing.py        # Data loading & train/test splitting
│   ├── evaluation.py             # MAE, Precision@K, Recall@K, NDCG@K metrics
│   ├── hybrid.py                 # 3-way weighted hybrid recommender
│   ├── recommendation.py         # Two-stage candidate pre-filtering & ranking
│   └── run_experiments.py        # End-to-end offline evaluation runner
├── tests/                        # FastAPI TestClient automated regression suite
├── requirements.txt
└── README.md
```

---

## Future Improvements

* **Full Sparse Ratings Matrix (`ml-25m` Scaling):** Migrate `train_matrix` itself from a pandas pivot table to a `scipy.sparse.csr_matrix` to support 25M+ ratings.
* **Personalized Stage-1 Retrieval:** Incorporate lightweight TF-IDF user-profile dot products alongside Bayesian-damped means in Stage 1 candidate generation to further boost niche-user recall.
* **Matrix Factorization (SVD / ALS):** Benchmark latent-factor models against the 3-way neighborhood hybrid.