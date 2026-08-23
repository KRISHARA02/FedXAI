"""Model update validation and sanity checking for FedXAI Phase 8."""

from typing import Dict, Optional, Tuple
import torch


def validate_client_update(
    client_id: str,
    update_weights: Optional[Dict[str, torch.Tensor]],
    global_weights: Dict[str, torch.Tensor],
) -> Tuple[bool, Optional[str]]:
    """Validate client model update tensors for architecture alignment, shapes, and numerical stability.

    Args:
        client_id: Client identifier.
        update_weights: State dict weights returned by local client.
        global_weights: Reference global model state dict.

    Returns:
        Tuple of (is_valid: bool, error_message: Optional[str]).
    """
    if update_weights is None or not isinstance(update_weights, dict):
        return False, f"Client '{client_id}' update is None or not a dictionary."

    # 1. Verify key alignment
    global_keys = set(global_weights.keys())
    client_keys = set(update_weights.keys())

    missing_keys = global_keys - client_keys
    if missing_keys:
        return False, f"Client '{client_id}' update is missing keys: {list(missing_keys)[:3]}"

    # 2. Verify tensor shapes & numerical sanity (no NaN or Inf)
    for key, g_tensor in global_weights.items():
        c_tensor = update_weights[key]

        if c_tensor.shape != g_tensor.shape:
            return False, f"Client '{client_id}' tensor '{key}' shape mismatch: Expected {g_tensor.shape}, got {c_tensor.shape}"

        if c_tensor.is_floating_point():
            if torch.isnan(c_tensor).any():
                return False, f"Client '{client_id}' tensor '{key}' contains NaN values."
            if torch.isinf(c_tensor).any():
                return False, f"Client '{client_id}' tensor '{key}' contains Infinite values."

    return True, None
