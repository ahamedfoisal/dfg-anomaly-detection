import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
import numpy as np

class AE(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

def train_autoencoder(X_train: np.ndarray, *, latent_dim=32, epochs=50, batch_size=1024, lr=1e-3,
                      weight_decay=1e-8, device=None) -> AE:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = X_train.shape[1]
    model = AE(input_dim, latent_dim=latent_dim).to(device)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train).float().to(device)),
        batch_size=batch_size,
        shuffle=True
    )

    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # BCE is correct for binary 0/1 inputs; decoder outputs raw logits (no sigmoid)
    crit = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, xb)
            loss.backward()
            opt.step()

    return model

def ae_scores(model: AE, X: np.ndarray, *, batch_size=256, device=None) -> np.ndarray:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X).float().to(device)),
        batch_size=batch_size,
        shuffle=False
    )
    scores = []
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb)
            # per-sample BCE reconstruction error: higher = worse fit = more anomalous
            err = nn.functional.binary_cross_entropy_with_logits(
                logits, xb, reduction="none"
            ).mean(dim=1)
            scores.append(err.cpu().numpy())
    return np.concatenate(scores)

