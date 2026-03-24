"""
uq/surrogate.py — Neural ODE surrogate model for fast simulation.

Replaces expensive multi-compartment ODE solves with a trained neural network
when the autoresearch loop needs rapid inner-loop iterations (~100x speedup).

Uses torchdiffeq for neural ODE training.
Train on ~500-1000 full simulations, then use surrogate for exploration,
falling back to the full model for validation.
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    warnings.warn("PyTorch not installed. Neural ODE surrogate unavailable.")

try:
    from torchdiffeq import odeint, odeint_adjoint
    TORCHDIFFEQ_AVAILABLE = True
except ImportError:
    TORCHDIFFEQ_AVAILABLE = False
    if TORCH_AVAILABLE:
        warnings.warn("torchdiffeq not installed. pip install torchdiffeq")

from config import DEVICE, RESULTS_DIR


# ─── NEURAL ODE DEFINITION ───────────────────────────────────────────────────

if TORCH_AVAILABLE:
    class ODEFunc(nn.Module):
        """Neural ODE function approximating the multi-scale BBB dynamics."""

        def __init__(self, n_state: int = 5, n_param: int = 10, hidden_dim: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_state + n_param, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, n_state),
            )
            # Initialize small weights for stability
            for m in self.net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.1)
                    nn.init.zeros_(m.bias)

        def forward(self, t: "torch.Tensor", y: "torch.Tensor") -> "torch.Tensor":
            # Concatenate state with time as additional feature
            t_expand = t.expand(y.shape[0], 1) if y.dim() > 1 else t.unsqueeze(0)
            # Note: params are expected to be stored as a class attribute
            inp = torch.cat([y, self.params.expand(y.shape[0], -1)], dim=-1) if y.dim() > 1 else torch.cat([y, self.params.squeeze(0)], dim=-1)
            return self.net(inp)

    class NeuralODESurrogate(nn.Module):
        """Full neural ODE surrogate for multi-scale simulation."""

        def __init__(
            self,
            n_state: int = 5,
            n_param: int = 10,
            hidden_dim: int = 64,
        ):
            super().__init__()
            self.ode_func = ODEFunc(n_state, n_param, hidden_dim)
            self.n_state = n_state
            self.n_param = n_param

        def forward(
            self,
            y0: "torch.Tensor",
            t: "torch.Tensor",
            params: "torch.Tensor",
        ) -> "torch.Tensor":
            """
            Integrate from y0 over time t with parameters params.

            Args:
                y0: initial state (batch, n_state)
                t: time points (n_timepoints,)
                params: system parameters (batch, n_param)

            Returns:
                Trajectory (n_timepoints, batch, n_state)
            """
            self.ode_func.params = params
            if TORCHDIFFEQ_AVAILABLE:
                traj = odeint(self.ode_func, y0, t, method="rk4")
            else:
                # Simple Euler fallback
                traj = [y0]
                y = y0.clone()
                for i in range(len(t) - 1):
                    dt = t[i + 1] - t[i]
                    dy = self.ode_func(t[i], y)
                    y = y + dt * dy
                    traj.append(y.clone())
                traj = torch.stack(traj, dim=0)
            return traj


def train_surrogate(
    simulation_history: list[tuple[dict, dict]],
    n_epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 32,
    save_path: str | None = None,
) -> "NeuralODESurrogate | None":
    """
    Train a neural ODE surrogate on simulation history.

    Args:
        simulation_history: list of (params_dict, sim_results_dict) tuples
        n_epochs: training epochs
        lr: learning rate
        batch_size: batch size
        save_path: path to save model weights

    Returns:
        Trained NeuralODESurrogate, or None if insufficient data or torch unavailable.
    """
    if not TORCH_AVAILABLE:
        warnings.warn("PyTorch required for surrogate training.")
        return None

    if len(simulation_history) < 50:
        warnings.warn(
            f"Only {len(simulation_history)} simulations. Need ≥50 for surrogate training."
        )
        return None

    # Extract parameter and state arrays
    # Parameters: 10 key parameters from covid_params
    param_keys = [
        "tissue_factor_concentration_pM", "antithrombin_fraction",
        "factor_VIII_fraction", "protein_C_fraction", "fibrinogen_multiplier",
        "C3_activation_rate_multiplier", "C5_cleavage_rate_multiplier",
        "MAC_formation_rate_multiplier", "tight_junction_degradation_rate", "repair_rate",
    ]

    # State: 5 BBB state variables
    state_keys = ["TJ_integrity", "BBB_permeability", "microglial_activation", "TNF_CNS", "IL6_CNS"]

    X_params, Y_trajs, valid_count = [], [], 0

    for params, results in simulation_history:
        param_vec = np.array([params.get(k, 0.0) for k in param_keys], dtype=np.float32)
        valid = True
        traj_cols = []
        for sk in state_keys:
            if sk in results and isinstance(results[sk], np.ndarray) and np.all(np.isfinite(results[sk])):
                traj_cols.append(results[sk])
            else:
                valid = False
                break

        if valid:
            traj = np.column_stack(traj_cols).astype(np.float32)
            X_params.append(param_vec)
            Y_trajs.append(traj)
            valid_count += 1

    if valid_count < 50:
        warnings.warn(f"Only {valid_count} valid simulations for training.")
        return None

    # Build tensors
    n_timesteps = min(len(t) for t in Y_trajs)
    Y_trajs = [t[:n_timesteps] for t in Y_trajs]

    X = torch.tensor(np.array(X_params))
    Y = torch.tensor(np.array(Y_trajs))  # (n_sim, n_t, n_state)
    t_tensor = torch.linspace(0, 1, n_timesteps)  # normalized time

    device = torch.device(DEVICE if DEVICE != "cpu" else "cpu")
    surrogate = NeuralODESurrogate(n_state=5, n_param=len(param_keys))
    surrogate = surrogate.to(device)

    optimizer = torch.optim.Adam(surrogate.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X, Y = X.to(device), Y.to(device)

    for epoch in range(n_epochs):
        surrogate.train()
        idx = torch.randperm(len(X))[:batch_size]
        X_batch = X[idx]
        Y_batch = Y[idx]
        y0_batch = Y_batch[:, 0, :]  # initial conditions from first timepoint

        optimizer.zero_grad()
        y_pred = surrogate(y0_batch, t_tensor.to(device), X_batch)
        # y_pred: (n_t, batch, n_state) → transpose to (batch, n_t, n_state)
        y_pred = y_pred.permute(1, 0, 2)

        loss = criterion(y_pred, Y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(surrogate.parameters(), 1.0)
        optimizer.step()

        if epoch % 20 == 0:
            print(f"  Surrogate epoch {epoch}/{n_epochs}, loss={loss.item():.4f}")

    if save_path:
        torch.save(surrogate.state_dict(), save_path)

    return surrogate


def predict_with_surrogate(
    surrogate: "NeuralODESurrogate",
    params: dict,
    t: np.ndarray,
    y0: np.ndarray | None = None,
    param_keys: list[str] | None = None,
) -> dict | None:
    """
    Use the surrogate model for fast simulation prediction.

    Args:
        surrogate: trained NeuralODESurrogate
        params: parameter dict
        t: time array
        y0: initial state (defaults to healthy-ish starting point)
        param_keys: ordered list of parameter keys

    Returns:
        dict of {species_name: np.ndarray}, or None on failure.
    """
    if not TORCH_AVAILABLE or surrogate is None:
        return None

    if param_keys is None:
        param_keys = [
            "tissue_factor_concentration_pM", "antithrombin_fraction",
            "factor_VIII_fraction", "protein_C_fraction", "fibrinogen_multiplier",
            "C3_activation_rate_multiplier", "C5_cleavage_rate_multiplier",
            "MAC_formation_rate_multiplier", "tight_junction_degradation_rate", "repair_rate",
        ]

    if y0 is None:
        y0 = np.array([0.6, 0.25, 0.15, 0.05, 0.03], dtype=np.float32)

    param_vec = torch.tensor([[params.get(k, 0.0) for k in param_keys]], dtype=torch.float32)
    y0_tensor = torch.tensor([y0], dtype=torch.float32)
    t_norm = torch.tensor(
        (t - t[0]) / (t[-1] - t[0] + 1e-8), dtype=torch.float32
    )

    try:
        surrogate.eval()
        with torch.no_grad():
            traj = surrogate(y0_tensor, t_norm, param_vec)
            # traj: (n_t, 1, n_state)
            traj_np = traj.squeeze(1).cpu().numpy()

        state_keys = ["TJ_integrity", "BBB_permeability", "microglial_activation", "TNF_CNS", "IL6_CNS"]
        return {key: traj_np[:, i] for i, key in enumerate(state_keys)}

    except Exception as exc:
        warnings.warn(f"Surrogate prediction failed: {exc}")
        return None
