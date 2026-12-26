from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Box:
    """All float32 inputs between lower and upper, including the batch dimension."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __post_init__(self) -> None:
        if self.lower.dtype != torch.float32 or self.upper.dtype != torch.float32:
            raise ValueError("lower and upper must be float32")
        if self.lower.shape != self.upper.shape:
            raise ValueError("lower and upper must have the same shape")
        if not (torch.isfinite(self.lower).all() and torch.isfinite(self.upper).all()):
            raise ValueError("the box has to be finite")
        if (self.lower > self.upper).any():
            raise ValueError("lower is above upper somewhere")

    @classmethod
    def uniform(cls, shape: tuple[int, ...], low: float, high: float) -> Box:
        """Same interval for every element."""
        return cls(
            torch.full(shape, low, dtype=torch.float32),
            torch.full(shape, high, dtype=torch.float32),
        )

    @classmethod
    def around(cls, x: torch.Tensor, eps: float) -> Box:
        """Box of radius eps around x."""
        return cls(x.detach() - eps, x.detach() + eps)

    def sample(self) -> torch.Tensor:
        """Sample a random input or corner with equal probability."""
        t = torch.rand(self.lower.shape)
        if torch.rand(()) < 0.5:
            t = t.round()
        x = self.lower + t * (self.upper - self.lower)
        return torch.clamp(x, self.lower, self.upper)
