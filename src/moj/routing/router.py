"""Cluster-based judge router — UniRoute §5.1 (arXiv 2502.08773), applied to judges.

Three steps, matching the paper:
  (i)   K-means over embeddings of an *unlabeled* prompt set -> K clusters.
  (ii)  Assign each *labeled* calibration prompt to its nearest cluster.
  (iii) Represent judge h by its per-cluster error vector
        Psi_k(h) = mean error of h on calibration prompts in cluster k.

At route time a prompt is assigned to its nearest centroid k and we pick
    argmin_h [ Psi_k(h) + lambda * cost(h) ]
which is the paper's cost-adjusted plug-in rule (Eq. 9/12).

Because a judge is just a per-cluster error vector, adding a new judge costs one
pass over the calibration set — no refitting, which is the whole point of the
UniRoute formulation and is what makes a growing judge pool cheap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from moj.routing.embed import DEFAULT_MODEL, Embedder


@dataclass(frozen=True)
class RouteResult:
    judge_id: str
    cluster_id: int
    cluster_distance: float
    alternatives: list[str]  # all judges, best -> worst, by cost-adjusted error


class JudgeRouter:
    """Fit with `fit`, route with `route`, persist with `save`/`load`."""

    def __init__(
        self,
        judges: list[str],
        n_clusters: int = 20,
        embedder: Embedder | None = None,
        costs: dict[str, float] | None = None,
        lambda_cost: float = 0.0,
        seed: int = 0,
    ):
        self.judges = list(judges)
        self.n_clusters = n_clusters
        self.embedder = embedder or Embedder(DEFAULT_MODEL)
        # cost in $ per judged prompt; only matters when lambda_cost > 0
        self.costs = costs or {j: 0.0 for j in judges}
        self.lambda_cost = lambda_cost
        self.seed = seed
        self.centroids_: np.ndarray | None = None
        # error_[j, k] = mean error of judge j on cluster k, in [0, 1]
        self.error_: np.ndarray | None = None
        self.counts_: np.ndarray | None = None

    # ---------- fit ----------

    def fit_structure(self, prompts: list[str]) -> JudgeRouter:
        """(i) Cluster an unlabeled prompt set."""
        if len(prompts) < self.n_clusters:
            raise ValueError(f"need >= {self.n_clusters} prompts, got {len(prompts)}")
        emb = self.embedder.encode(prompts)
        km = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10)
        km.fit(emb)
        self.centroids_ = km.cluster_centers_.astype(np.float32)
        return self

    def calibrate(self, prompts: list[str], labels: list[dict[str, int]]) -> JudgeRouter:
        """(ii)+(iii) Per-cluster error vector per judge.

        labels[i] maps judge_id -> 1 if the judge was RIGHT on prompt i, else 0
        (same convention as the calibration file; we store error = 1 - correct).

        Clusters where a judge has no calibration data fall back to that judge's
        global error, so routing never crashes on a sparse cluster the way a
        hard per-cell requirement would.
        """
        if self.centroids_ is None:
            raise RuntimeError("call fit_structure first")
        assign = self.assign(prompts)
        n_j, n_k = len(self.judges), self.n_clusters
        sums = np.zeros((n_j, n_k))
        counts = np.zeros((n_j, n_k))
        for k, lab in zip(assign, labels):
            for ji, judge in enumerate(self.judges):
                if judge in lab:
                    sums[ji, k] += 1.0 - float(lab[judge])  # error
                    counts[ji, k] += 1.0

        global_err = np.where(
            counts.sum(axis=1) > 0, sums.sum(axis=1) / np.maximum(counts.sum(axis=1), 1), 0.5
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            error = np.where(counts > 0, sums / np.maximum(counts, 1), global_err[:, None])
        self.error_ = error
        self.counts_ = counts
        return self

    def fit(
        self, structure_prompts: list[str], calib_prompts: list[str], calib_labels: list[dict]
    ) -> JudgeRouter:
        return self.fit_structure(structure_prompts).calibrate(calib_prompts, calib_labels)

    # ---------- route ----------

    def assign(self, prompts: list[str]) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("router is not fitted")
        emb = self.embedder.encode(prompts)
        d = np.linalg.norm(emb[:, None, :] - self.centroids_[None, :, :], axis=2)
        return d.argmin(axis=1)

    def _adjusted(self, k: int) -> np.ndarray:
        cost = np.array([self.costs.get(j, 0.0) for j in self.judges])
        return self.error_[:, k] + self.lambda_cost * cost

    def route(self, prompt: str) -> RouteResult:
        return self.route_batch([prompt])[0]

    def route_batch(self, prompts: list[str]) -> list[RouteResult]:
        if self.error_ is None:
            raise RuntimeError("router is not calibrated")
        emb = self.embedder.encode(prompts)
        d = np.linalg.norm(emb[:, None, :] - self.centroids_[None, :, :], axis=2)
        out = []
        for i in range(len(prompts)):
            k = int(d[i].argmin())
            order = np.argsort(self._adjusted(k), kind="stable")
            out.append(
                RouteResult(
                    judge_id=self.judges[int(order[0])],
                    cluster_id=k,
                    cluster_distance=float(d[i, k]),
                    alternatives=[self.judges[j] for j in order],
                )
            )
        return out

    # ---------- inspection ----------

    def best_judge_per_cluster(self) -> list[str]:
        return [self.judges[int(np.argmin(self._adjusted(k)))] for k in range(self.n_clusters)]

    def quality_matrix(self) -> dict[str, list[float]]:
        """Per-cluster accuracy (1 - error) per judge, for the heatmap."""
        return {j: (1.0 - self.error_[i]).tolist() for i, j in enumerate(self.judges)}

    # ---------- persistence ----------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path / "arrays.npz",
            centroids=self.centroids_,
            error=self.error_,
            counts=self.counts_,
        )
        (path / "meta.json").write_text(
            json.dumps(
                {
                    "judges": self.judges,
                    "n_clusters": self.n_clusters,
                    "costs": self.costs,
                    "lambda_cost": self.lambda_cost,
                    "seed": self.seed,
                    "embedding_model": self.embedder.model,
                    "embedding_backend": self.embedder.backend,
                },
                indent=2,
            )
        )
        return path

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> JudgeRouter:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        router = cls(
            judges=meta["judges"],
            n_clusters=meta["n_clusters"],
            embedder=embedder
            or Embedder(meta["embedding_model"], backend=meta["embedding_backend"]),
            costs=meta["costs"],
            lambda_cost=meta["lambda_cost"],
            seed=meta["seed"],
        )
        with np.load(path / "arrays.npz") as z:
            router.centroids_ = z["centroids"]
            router.error_ = z["error"]
            router.counts_ = z["counts"]
        return router
