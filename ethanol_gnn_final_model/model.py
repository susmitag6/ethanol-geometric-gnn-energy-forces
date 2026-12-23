
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent

IMPROVED_CUTOFF = 5.0
RBF_GAMMA = 8.0

# Load fixed graph connectivity
with np.load(MODEL_DIR / "graph_geometry.npz") as graph:
    edge_i = torch.from_numpy(graph["edge_i"])
    edge_j = torch.from_numpy(graph["edge_j"])
    triplet_i = torch.from_numpy(graph["triplet_i"])
    triplet_j = torch.from_numpy(graph["triplet_j"])
    triplet_k = torch.from_numpy(graph["triplet_k"])

# Load exact radial basis centers
improved_centers = torch.from_numpy(
    np.load(MODEL_DIR / "radial_centers.npy")
)


def radial_basis(d):

    centers = improved_centers.to(d.device)

    return torch.exp(
        -RBF_GAMMA *
        (d.unsqueeze(-1) - centers).square()
    )

def cosine_cutoff(d, cutoff):

    return torch.where(
        d < cutoff,
        0.5 * (
            torch.cos(torch.pi * d / cutoff)
            + 1.0
        ),
        torch.zeros_like(d)
    )

def angular_geometry(R):

    i = triplet_i.to(R.device)
    j = triplet_j.to(R.device)
    k = triplet_k.to(R.device)

    # Two vectors originating from central atom
    v_ij = R[:, j, :] - R[:, i, :]
    v_ik = R[:, k, :] - R[:, i, :]

    d_ij = v_ij.norm(dim=-1)
    d_ik = v_ik.norm(dim=-1)

    # Cosine of the angle
    cos_theta = (
        (v_ij * v_ik).sum(dim=-1)
        / (d_ij * d_ik).clamp_min(1e-8)
    )

    # Angular basis
    angular_basis = torch.stack(
        [
            torch.ones_like(cos_theta),
            cos_theta,
            0.5 * (3.0 * cos_theta.square() - 1.0)
        ],
        dim=-1
    )

    # Radial information for both neighbors
    rbf_ij = radial_basis(d_ij)
    rbf_ik = radial_basis(d_ik)

    # Symmetric radial features under j-k exchange
    radial_sum = rbf_ij + rbf_ik
    radial_product = rbf_ij * rbf_ik

    triplet_features = torch.cat(
        [
            radial_sum,
            radial_product,
            angular_basis
        ],
        dim=-1
    )

    # Both neighbors must be within the cutoff
    weights = (
        cosine_cutoff(d_ij, IMPROVED_CUTOFF)
        * cosine_cutoff(d_ik, IMPROVED_CUTOFF)
    )

    return triplet_features, weights, cos_theta

class AngularInteraction(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()

        self.radial_net = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.angular_net = nn.Sequential(
            nn.Linear(35, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.update_net = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(
        self, H, rbf, edge_weights,
        triplet_features, triplet_weights
    ):

        i = edge_i.to(H.device)
        j = edge_j.to(H.device)

        ti = triplet_i.to(H.device)
        tj = triplet_j.to(H.device)
        tk = triplet_k.to(H.device)

        # Radial messages
        radial_messages = (
            H[:, j, :]
            * self.radial_net(rbf)
            * edge_weights.unsqueeze(-1)
        )

        radial_agg = torch.zeros_like(H)

        radial_agg.index_add_(
            1, i, radial_messages
        )

        # Symmetric neighbor representation
        H_jk = H[:, tj, :] * H[:, tk, :]

        # Angular messages
        angular_messages = (
            H_jk
            * self.angular_net(triplet_features)
            * triplet_weights.unsqueeze(-1)
        )

        angular_agg = torch.zeros_like(H)

        angular_agg.index_add_(
            1, ti, angular_messages
        )

        # Combine radial and angular information
        combined = torch.cat(
            [H, radial_agg, angular_agg],
            dim=-1
        )

        return H + self.update_net(combined)

class ImprovedGNN(nn.Module):

    def __init__(
        self, Z, hidden_dim=32, n_layers=3
    ):
        super().__init__()

        self.register_buffer("Z", Z.clone())

        self.embedding = nn.Embedding(
            10, hidden_dim
        )

        self.interactions = nn.ModuleList(
            [
                AngularInteraction(hidden_dim)
                for _ in range(n_layers)
            ]
        )

        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, R):

        B = R.shape[0]

        i = edge_i.to(R.device)
        j = edge_j.to(R.device)

        # Radial geometry
        d = (
            R[:, j, :] - R[:, i, :]
        ).norm(dim=-1)

        rbf = radial_basis(d)

        edge_weights = cosine_cutoff(
            d, IMPROVED_CUTOFF
        )

        # Angular geometry
        triplet_features, triplet_weights, _ = (
            angular_geometry(R)
        )

        # Initial atomic embeddings
        H = self.embedding(self.Z)
        H = H.unsqueeze(0).expand(B, -1, -1)

        # Independent interaction layers
        for layer in self.interactions:

            H = layer(
                H,
                rbf,
                edge_weights,
                triplet_features,
                triplet_weights
            )

        # Atom-wise energy prediction
        E_atomic = self.energy_head(H).squeeze(-1)

        return E_atomic.sum(dim=1)


def load_model(device="cpu"):

    checkpoint = torch.load(
        MODEL_DIR / "ethanol_radial_angular_gnn.pt",
        map_location="cpu",
        weights_only=True
    )

    metadata = checkpoint["metadata"]
    architecture = metadata["architecture"]

    model = ImprovedGNN(
        Z=checkpoint["model_state_dict"]["Z"],
        hidden_dim=architecture["hidden_dim"],
        n_layers=architecture["num_interaction_layers"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    return model, metadata


def predict_energy_forces(model, R, metadata):

    parameter = next(model.parameters())

    R = torch.as_tensor(
        R,
        dtype=parameter.dtype,
        device=parameter.device
    )

    if R.ndim == 2:
        R = R.unsqueeze(0)

    if R.ndim != 3 or R.shape[1:] != (9, 3):
        raise ValueError(
            "Expected coordinates of shape (9, 3) "
            "or (batch_size, 9, 3)."
        )

    with torch.enable_grad():

        R = R.detach().clone().requires_grad_(True)

        E_shifted = model(R)

        F = -torch.autograd.grad(
            E_shifted.sum(),
            R,
            create_graph=False
        )[0]

    E = (
        E_shifted.detach().cpu().numpy().astype(np.float64)
        + metadata["energy_reference"]
    )

    return E, F.detach().cpu().numpy()
