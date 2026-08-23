"""Differential Privacy (DP) Engine and Privacy Accountant for FedXAI Phase 8."""

from typing import Dict, Tuple, Any, Optional
import numpy as np
import torch


def compute_update_l2_norm(update_dict: Dict[str, torch.Tensor]) -> float:
    """Compute overall L2 norm across all floating-point parameter tensors in an update dictionary."""
    total_sq_norm = 0.0
    for tensor in update_dict.values():
        if tensor.is_floating_point():
            total_sq_norm += torch.sum(tensor ** 2).item()
    return float(np.sqrt(total_sq_norm))


def apply_differential_privacy(
    client_weights: Dict[str, torch.Tensor],
    global_weights: Dict[str, torch.Tensor],
    clip_norm: float = 1.0,
    noise_multiplier: float = 1.1,
    dp_enabled: bool = True,
    seed: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], float, bool]:
    """Apply L2 Norm Update Clipping and Gaussian Noise Addition to local model updates.

    Args:
        client_weights: Local model state_dict after local training.
        global_weights: Global model state_dict before local training.
        clip_norm: Maximum allowed update L2 norm threshold C.
        noise_multiplier: Gaussian noise scale sigma (noise_std = sigma * C).
        dp_enabled: Toggle DP protection on/off.
        seed: Random seed for noise generation.

    Returns:
        Tuple containing (protected_weights_dict, original_l2_norm, is_clipped).
    """
    if seed is not None:
        torch.manual_seed(seed)

    # 1. Compute delta update: Delta_W = W_client - W_global
    delta_update: Dict[str, torch.Tensor] = {}
    for key, c_tensor in client_weights.items():
        g_tensor = global_weights[key]
        if c_tensor.is_floating_point():
            delta_update[key] = c_tensor - g_tensor
        else:
            delta_update[key] = c_tensor.clone()

    # 2. Calculate L2 norm of update
    update_l2_norm = compute_update_l2_norm(delta_update)
    is_clipped = False

    # 3. L2 Norm Clipping
    clip_factor = 1.0
    if clip_norm > 0 and update_l2_norm > clip_norm:
        clip_factor = clip_norm / max(update_l2_norm, 1e-6)
        is_clipped = True

    protected_weights: Dict[str, torch.Tensor] = {}

    for key, g_tensor in global_weights.items():
        if g_tensor.is_floating_point():
            clipped_delta = delta_update[key] * clip_factor

            # 4. Add Gaussian Noise if DP is enabled
            if dp_enabled and noise_multiplier > 0:
                noise_std = noise_multiplier * clip_norm
                noise = torch.randn_like(g_tensor) * noise_std
                protected_delta = clipped_delta + noise
            else:
                protected_delta = clipped_delta

            protected_weights[key] = g_tensor + protected_delta
        else:
            protected_weights[key] = client_weights[key].clone()

    return protected_weights, update_l2_norm, is_clipped


def compute_privacy_budget(
    num_rounds: int,
    num_clients: int = 3,
    clients_per_round: int = 3,
    noise_multiplier: float = 1.1,
    clip_norm: float = 1.0,
    delta: float = 1e-5,
    dp_enabled: bool = True,
) -> Dict[str, Any]:
    """Compute RDP / Subsampled Gaussian Privacy Accountant (Epsilon, Delta).

    Args:
        num_rounds: Total FL rounds.
        num_clients: Total client population size.
        clients_per_round: Participating clients per round.
        noise_multiplier: Gaussian noise scale sigma.
        clip_norm: Clipping threshold C.
        delta: Target privacy failure probability delta.
        dp_enabled: Whether DP is enabled.

    Returns:
        Dict containing epsilon, delta, noise_multiplier, clip_norm, dp_enabled.
    """
    if not dp_enabled or noise_multiplier <= 0:
        return {
            "dp_enabled": False,
            "epsilon": float("inf"),
            "delta": delta,
            "clip_norm": clip_norm,
            "noise_multiplier": noise_multiplier,
            "accounting_method": "DP Disabled (Baseline)",
        }

    q = float(clients_per_round) / float(max(num_clients, 1))  # Subsampling ratio
    sigma = max(noise_multiplier, 0.01)

    term1 = (num_rounds * (q ** 2)) / (sigma ** 2)
    term2 = np.sqrt((2.0 * num_rounds * (q ** 2) * np.log(1.0 / max(delta, 1e-15))) / (sigma ** 2))
    epsilon = float(term1 + term2)

    return {
        "dp_enabled": True,
        "epsilon": round(epsilon, 4),
        "delta": delta,
        "clip_norm": clip_norm,
        "noise_multiplier": noise_multiplier,
        "accounting_method": "RÉNYI DP / Subsampled Gaussian Accountant",
    }
