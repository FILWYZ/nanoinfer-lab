"""Auditable numerical comparison reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class ComparisonReport:
    name: str
    reference_shape: tuple[int, ...]
    candidate_shape: tuple[int, ...]
    max_absolute_error: float
    mean_absolute_error: float
    greedy_token_match: bool | None
    atol: float
    rtol: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise AssertionError(
                f"{self.name} comparison failed: "
                f"reference_shape={self.reference_shape}, "
                f"candidate_shape={self.candidate_shape}, "
                f"max_abs={self.max_absolute_error}, "
                f"mean_abs={self.mean_absolute_error}, "
                f"atol={self.atol}, rtol={self.rtol}"
            )


def compare_tensors(
    name: str,
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    compare_greedy_tokens: bool = False,
) -> ComparisonReport:
    if not isinstance(reference, torch.Tensor) or not isinstance(
        candidate, torch.Tensor
    ):
        raise TypeError("reference and candidate must be torch.Tensor objects")
    reference_shape = tuple(reference.shape)
    candidate_shape = tuple(candidate.shape)
    shape_match = reference_shape == candidate_shape
    if shape_match:
        difference = (reference.double() - candidate.double()).abs()
        max_error = float(difference.max().item()) if difference.numel() else 0.0
        mean_error = float(difference.mean().item()) if difference.numel() else 0.0
        close = bool(torch.allclose(reference, candidate, atol=atol, rtol=rtol))
    else:
        max_error = float("inf")
        mean_error = float("inf")
        close = False

    greedy_match: bool | None = None
    if compare_greedy_tokens and shape_match:
        if reference.ndim < 2:
            raise ValueError("greedy comparison requires logits with rank >= 2")
        reference_last = reference if reference.ndim == 2 else reference[..., -1, :]
        candidate_last = candidate if candidate.ndim == 2 else candidate[..., -1, :]
        greedy_match = bool(
            torch.equal(
                reference_last.argmax(dim=-1),
                candidate_last.argmax(dim=-1),
            )
        )
    passed = close and (greedy_match is not False)
    return ComparisonReport(
        name=name,
        reference_shape=reference_shape,
        candidate_shape=candidate_shape,
        max_absolute_error=max_error,
        mean_absolute_error=mean_error,
        greedy_token_match=greedy_match,
        atol=float(atol),
        rtol=float(rtol),
        passed=passed,
    )
