import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class UserBasedCollaborativeFiltering:
    """
    Mean-centered, user-based collaborative filtering using Pearson
    correlation between users with optional similarity shrinkage and
    Bayesian user-mean damping.
    """

    def __init__(
        self,
        train_ratings,
        min_common_ratings=5,
        shrinkage_beta=25.0,
        damping=10.0,
    ):
        self.train_ratings = train_ratings.copy()
        self.min_common_ratings = min_common_ratings
        self.shrinkage_beta = shrinkage_beta
        self.damping = damping

        self.train_matrix = self.train_ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating",
        )
        self.raw_user_means = self.train_matrix.mean(axis=1)
        self.movie_means = self.train_ratings.groupby("movieId")["rating"].mean()

        if damping > 0:
            global_mean = float(self.train_ratings["rating"].mean())
            user_stats = self.train_ratings.groupby("userId")["rating"].agg(
                ["sum", "count"]
            )
            self.user_means = (
                user_stats["sum"] + damping * global_mean
            ) / (user_stats["count"] + damping)
        else:
            self.user_means = self.raw_user_means

        # Columns must be users for .corr(), so transpose first.
        raw_similarity = self.train_matrix.T.corr(
            method="pearson",
            min_periods=min_common_ratings,
        )

        if shrinkage_beta > 0:
            rated_mask = self.train_matrix.notna().astype(float)
            common_counts = rated_mask.dot(rated_mask.T)
            shrinkage_weight = common_counts / (common_counts + shrinkage_beta)
            self.user_similarity = raw_similarity * shrinkage_weight
        else:
            self.user_similarity = raw_similarity

    def _get_top_neighbors(self, target_user_id, movie_id, number_of_neighbors=20):
        """Return top-k positively correlated users who rated movie_id."""
        if target_user_id not in self.train_matrix.index:
            return pd.Series(dtype=float)
        if movie_id not in self.train_matrix.columns:
            return pd.Series(dtype=float)

        rated_users = self.train_matrix[movie_id].dropna().index
        similarities = self.user_similarity.loc[target_user_id].drop(target_user_id)
        similarities = similarities[similarities.index.isin(rated_users)]
        similarities = similarities[similarities > 0]

        return similarities.sort_values(ascending=False).head(number_of_neighbors)

    def predict_rating(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
        min_neighbors=3,
    ):
        """Predict one user's rating for one movie; return None if unsupported."""
        neighbors = self._get_top_neighbors(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )

        if len(neighbors) < min_neighbors:
            return None

        target_user_mean = self.user_means.loc[target_user_id]
        neighbor_ratings = self.train_matrix.loc[neighbors.index, movie_id]
        neighbor_means = self.user_means.loc[neighbors.index]

        deviations = neighbor_ratings - neighbor_means
        similarity_sum = float(neighbors.sum())

        if similarity_sum == 0:
            return None

        weighted_deviation_sum = float((neighbors * deviations).sum())
        prediction = target_user_mean + (weighted_deviation_sum / similarity_sum)

        return float(np.clip(prediction, 0.5, 5.0))

    def count_supporting_neighbors(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
    ):
        """Count the top positive-similarity neighbors who rated this movie."""
        neighbors = self._get_top_neighbors(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )
        return len(neighbors)


class ItemBasedCollaborativeFiltering:
    """
    Mean-centered, item-based collaborative filtering using chunked Pearson
    correlation stored as a Top-K scipy.sparse.csr_matrix (float32) for
    low-memory production deployment.
    """

    def __init__(
        self,
        train_ratings,
        min_common_users=5,
        shrinkage_beta=25.0,
        damping=5.0,
        top_k_store=100,
    ):
        self.train_ratings = train_ratings.copy()
        self.min_common_users = min_common_users
        self.shrinkage_beta = shrinkage_beta
        self.damping = damping
        self.top_k_store = top_k_store

        self.train_matrix = self.train_ratings.pivot(
            index="userId",
            columns="movieId",
            values="rating",
        ).astype(np.float32)

        self.user_means = self.train_matrix.mean(axis=1)
        self.movie_means = self.train_ratings.groupby("movieId")["rating"].mean()

        if damping > 0:
            global_mean = float(self.train_ratings["rating"].mean())
            movie_stats = self.train_ratings.groupby("movieId")["rating"].agg(
                ["sum", "count"]
            )
            self.item_baseline_means = (
                movie_stats["sum"] + damping * global_mean
            ) / (movie_stats["count"] + damping)
        else:
            self.item_baseline_means = self.movie_means

        # Build Top-K sparse item similarity matrix without allocating dense 9724x9724 RAM
        self.idx_to_movie_id = self.train_matrix.columns.to_numpy()
        self.movie_id_to_idx = {
            int(mid): idx for idx, mid in enumerate(self.idx_to_movie_id)
        }
        self.item_similarity_csr = self._build_sparse_similarity()

    def _build_sparse_similarity(self, chunk_size=500):
        """Compute mean-centered Pearson correlations in chunks and store Top-K in CSR."""
        ratings_np = self.train_matrix.to_numpy(dtype=np.float32)  # (n_users, n_items)
        n_items = ratings_np.shape[1]

        rated_mask = (~np.isnan(ratings_np)).astype(np.float32)
        col_means = np.nanmean(ratings_np, axis=0)
        centered = np.where(np.isnan(ratings_np), 0.0, ratings_np - col_means).astype(np.float32)

        data_list = []
        indices_list = []
        indptr = [0]

        for start in range(0, n_items, chunk_size):
            end = min(start + chunk_size, n_items)
            c_chunk = centered[:, start:end]        # (n_users, chunk)
            m_chunk = rated_mask[:, start:end]      # (n_users, chunk)

            # Pairwise common rater counts for this chunk: (chunk, n_items)
            common_counts = m_chunk.T @ rated_mask

            # Pairwise Pearson numerator & exact co-rated norms: (chunk, n_items)
            numerator = c_chunk.T @ centered
            norm_a = np.sqrt((c_chunk ** 2).T @ rated_mask)
            norm_b = np.sqrt(m_chunk.T @ (centered ** 2))
            denom = norm_a * norm_b

            with np.errstate(divide="ignore", invalid="ignore"):
                sim = np.where(denom > 0, numerator / denom, 0.0).astype(np.float32)

            # Enforce minimum common users and apply shrinkage
            sim[common_counts < self.min_common_users] = 0.0
            if self.shrinkage_beta > 0:
                sim *= (common_counts / (common_counts + self.shrinkage_beta)).astype(np.float32)

            # Zero out self-similarity and negative correlations
            for row_offset in range(end - start):
                sim[row_offset, start + row_offset] = 0.0
            sim[sim <= 0.0] = 0.0

            # Keep only Top-K neighbors per item in this chunk
            for row_offset in range(end - start):
                row = sim[row_offset]
                pos_idx = np.flatnonzero(row)
                if len(pos_idx) > self.top_k_store:
                    top_local = np.argpartition(row[pos_idx], -self.top_k_store)[-self.top_k_store:]
                    pos_idx = pos_idx[top_local]

                # Sort descending so CSR rows are already ordered by similarity
                order = np.argsort(row[pos_idx])[::-1]
                pos_idx = pos_idx[order]

                data_list.append(row[pos_idx].astype(np.float32))
                indices_list.append(pos_idx.astype(np.int32))
                indptr.append(indptr[-1] + len(pos_idx))

        data = np.concatenate(data_list) if data_list else np.array([], dtype=np.float32)
        indices = np.concatenate(indices_list) if indices_list else np.array([], dtype=np.int32)
        return csr_matrix((data, indices, np.array(indptr, dtype=np.int32)), shape=(n_items, n_items))

    def _get_top_similar_items(self, target_user_id, movie_id, number_of_neighbors=20):
        """Return top-k positively correlated movies already rated by target_user_id."""
        if target_user_id not in self.train_matrix.index:
            return pd.Series(dtype=float)
        if movie_id not in self.movie_id_to_idx:
            return pd.Series(dtype=float)

        movie_idx = self.movie_id_to_idx[movie_id]
        row = self.item_similarity_csr.getrow(movie_idx)
        if row.nnz == 0:
            return pd.Series(dtype=float)

        neighbor_movie_ids = self.idx_to_movie_id[row.indices]
        user_rated_movies = self.train_matrix.loc[target_user_id].dropna().index

        mask = np.isin(neighbor_movie_ids, user_rated_movies)
        if not np.any(mask):
            return pd.Series(dtype=float)

        filtered_ids = neighbor_movie_ids[mask][:number_of_neighbors]
        filtered_sims = row.data[mask][:number_of_neighbors]

        return pd.Series(filtered_sims, index=filtered_ids, dtype=float)

    def predict_rating(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
        min_neighbors=3,
    ):
        """Predict one user's rating for one movie using similar items they rated."""
        similar_items = self._get_top_similar_items(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )

        if len(similar_items) < min_neighbors:
            return None

        target_movie_mean = self.item_baseline_means.loc[movie_id]
        user_item_ratings = self.train_matrix.loc[target_user_id, similar_items.index]
        similar_item_means = self.item_baseline_means.loc[similar_items.index]

        deviations = user_item_ratings - similar_item_means
        similarity_sum = float(similar_items.sum())

        if similarity_sum == 0:
            return None

        weighted_deviation_sum = float((similar_items * deviations).sum())
        prediction = target_movie_mean + (weighted_deviation_sum / similarity_sum)

        return float(np.clip(prediction, 0.5, 5.0))

    def count_supporting_neighbors(
        self,
        target_user_id,
        movie_id,
        number_of_neighbors=20,
    ):
        """Count the top positively similar movies rated by target_user_id."""
        similar_items = self._get_top_similar_items(
            target_user_id=target_user_id,
            movie_id=movie_id,
            number_of_neighbors=number_of_neighbors,
        )
        return len(similar_items)