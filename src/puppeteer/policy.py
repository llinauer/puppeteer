"""A small deterministic policy and its validated parameter-edit format."""

from math import isfinite, sqrt
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class Policy(nn.Module):
    """An eight-unit tanh network with greedy discrete actions on the CPU."""

    def __init__(self, observations: int, actions: int, seed: int):
        super().__init__()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def parameter(shape: tuple[int, ...], fan_in: int) -> nn.Parameter:
            bound = 1 / sqrt(fan_in)
            tensor = torch.empty(shape, dtype=torch.float32, device="cpu")
            return nn.Parameter(tensor.uniform_(-bound, bound, generator=generator))

        self.hidden_weight = parameter((8, observations), observations)
        self.hidden_bias = parameter((8,), observations)
        self.output_weight = parameter((actions, 8), 8)
        self.output_bias = parameter((actions,), 8)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        hidden = F.linear(observation, self.hidden_weight, self.hidden_bias).tanh()
        return F.linear(hidden, self.output_weight, self.output_bias)

    @torch.no_grad()
    def act(self, observation: Any) -> int:
        inputs = torch.as_tensor(observation, dtype=torch.float32, device="cpu")
        return int(self(inputs).argmax().item())

    def snapshot(self) -> dict[str, list]:
        """Return an independent JSON-compatible copy of every named tensor."""
        return {name: value.detach().tolist() for name, value in self.named_parameters()}

    @torch.no_grad()
    def apply(self, patch: Any) -> None:
        """Apply a patch, changing no parameters if any edit is invalid."""
        if not isinstance(patch, dict) or patch.keys() != {"edits"}:
            raise ValueError("patch must have exactly an 'edits' field")
        if not isinstance(patch["edits"], list):
            raise ValueError("edits must be a list")

        parameters = dict(self.named_parameters())
        pending: dict[str, dict[int, float]] = {}
        limit = torch.finfo(torch.float32).max
        for edit in patch["edits"]:
            if not isinstance(edit, dict) or edit.keys() != {"tensor", "indices", "values"}:
                raise ValueError("each edit must have tensor, indices and values fields")
            name, indices, values = edit["tensor"], edit["indices"], edit["values"]
            if not isinstance(name, str) or name not in parameters:
                raise ValueError("unknown tensor")
            if not isinstance(indices, list) or not isinstance(values, list):
                raise ValueError("indices and values must be lists")

            size = parameters[name].numel()
            positions = indices if indices else range(size)
            if len(positions) != len(values):
                raise ValueError("indices and values must have matching lengths")

            assignments = pending.setdefault(name, {})
            for index, value in zip(positions, values):
                if type(index) is not int or not 0 <= index < size:
                    raise ValueError(f"invalid flat index for {name}")
                if index in assignments:
                    raise ValueError(f"duplicate assignment to {name}[{index}]")
                if type(value) not in (int, float):
                    raise ValueError("values must be numbers")
                try:
                    number = float(value)
                except OverflowError as exc:
                    raise ValueError("values must be finite float32 numbers") from exc
                if not isfinite(number) or abs(number) > limit:
                    raise ValueError("values must be finite float32 numbers")
                assignments[index] = number

        for name, assignments in pending.items():
            flat = parameters[name].view(-1)
            flat[list(assignments)] = flat.new_tensor(list(assignments.values()))
