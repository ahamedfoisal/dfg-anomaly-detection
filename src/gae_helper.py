import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


UPSTREAM_GAE_DIR = Path(__file__).resolve().parent / "vendor" / "gae_anomaly_detection"
if str(UPSTREAM_GAE_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_GAE_DIR))

try:
    from utils import GAE, train_gae
    from torch_geometric.data import Data
except ModuleNotFoundError as exc:
    if exc.name == "torch_geometric":
        raise ModuleNotFoundError(
            "The vendored gae_anomaly_detection defender requires torch-geometric. "
            "Install it with: python3 -m pip install torch-geometric"
        ) from exc
    raise


def _knn_edge_index(features, k=5):
    """Quiet cosine k-NN graph; k is clipped when the batch is smaller than k+1."""
    n = int(features.shape[0])
    k_eff = max(1, min(int(k), n - 1))
    feats = normalize(np.asarray(features, dtype=np.float32), norm="l2", axis=1)
    indices = (
        NearestNeighbors(n_neighbors=k_eff + 1, metric="cosine")
        .fit(feats)
        .kneighbors(feats, return_distance=False)
    )
    row = np.repeat(np.arange(n), k_eff)
    col = indices[:, 1:].reshape(-1)
    src = np.concatenate([row, col, np.arange(n)])
    dst = np.concatenate([col, row, np.arange(n)])
    edges = np.unique(np.vstack([src, dst]), axis=1)
    return torch.from_numpy(edges).long()


class GAEDefender:
    """Adapter exposing the original gae_anomaly_detection model to OMRQ."""

    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        latent_dim=64,
        epochs=200,
        learning_rate=0.05,
        k_neighbors=5,
        seed=42,
        device=None,
    ):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.k_neighbors = k_neighbors
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GAE(input_dim, hidden_dim, latent_dim).to(self.device)

    def _graph(self, X):
        X = np.asarray(X, dtype=np.float32)
        edge_index = _knn_edge_index(X, k=self.k_neighbors).to(self.device)
        return Data(
            x=torch.from_numpy(X).to(self.device),
            edge_index=edge_index,
        )

    def fit(self, X_benign):
        self.model, _ = train_gae(
            self.model,
            self._graph(X_benign),
            num_epochs=self.epochs,
            learning_rate=self.learning_rate,
            verbose=False,
            seed=self.seed,
        )
        return self

    @torch.no_grad()
    def score_samples(self, X):
        self.model.eval()
        graph = self._graph(X)
        z = self.model.encode(graph.x, graph.edge_index)
        scores = self.model.compute_anomaly_scores(z, graph.edge_index)
        return scores.cpu().numpy().astype(np.float64)
