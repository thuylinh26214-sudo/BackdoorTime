import math
import torch
from torch import nn


class ScaleTargetOperator(nn.Module):
    """
    Differentiable functional target operator.

    T_psi(y)_i = exp(log_scale) * y_i, for target variables.
                 y_i, otherwise.

    Expected input shape: [..., prediction_horizon, variables]
    """

    def __init__(
        self,
        num_variables: int,
        target_indices,
        initial_scale: float = 1.3,
    ):
        super().__init__()

        if num_variables <= 0:
            raise ValueError("num_variables must be positive")

        if initial_scale <= 0:
            raise ValueError("initial_scale must be positive")

        indices = tuple(int(i) for i in target_indices)

        if not indices:
            raise ValueError("target_indices cannot be empty")

        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate target indices")

        if min(indices) < 0 or max(indices) >= num_variables:
            raise ValueError("Target index out of range")

        mask = torch.zeros(num_variables, dtype=torch.bool)
        mask[list(indices)] = True

        self.register_buffer("target_mask", mask)

        # Positive, learnable scale parameter.
        self.log_scale = nn.Parameter(
            torch.tensor(
                math.log(initial_scale),
                dtype=torch.float32,
            )
        )

        self.num_variables = num_variables
        self.target_indices = indices

    @property
    def scale(self):
        return torch.exp(self.log_scale)

    def forward(self, y):
        if not torch.is_floating_point(y):
            raise TypeError("Target must be floating point")

        if y.ndim < 2:
            raise ValueError("Expected [..., horizon, variables]")

        if y.shape[-1] != self.num_variables:
            raise ValueError(
                f"Expected {self.num_variables} variables, "
                f"got {y.shape[-1]}"
            )

        scale = self.scale.to(
            device=y.device,
            dtype=y.dtype,
        )

        mask = self.target_mask.to(
            device=y.device,
            dtype=y.dtype,
        )

        mask = mask.view(
            *([1] * (y.ndim - 1)),
            self.num_variables,
        )

        factor = 1.0 + mask * (scale - 1.0)

        # Never modify the original clean future in-place.
        return y * factor
