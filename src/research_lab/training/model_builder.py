from __future__ import annotations

from dataclasses import dataclass

from research_lab.types import ArchitectureSpec

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None


@dataclass
class BuiltModel:
    model: object
    param_count: int


def _count_params(model: object) -> int:
    if nn is None:
        return 0
    assert isinstance(model, nn.Module)
    return sum(p.numel() for p in model.parameters())


def _ensure_budget(param_count: int, budget: int) -> None:
    if param_count > budget:
        raise ValueError(f"Model exceeds budget: {param_count:,} > {budget:,}")


if nn is not None:

    class DenseBackbone(nn.Module):  # type: ignore[misc]
        def __init__(self, vocab_size: int, width: int, depth: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, width)
            self.layers = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.GELU()) for _ in range(depth)])
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, vocab_size)

        def forward(self, input_ids):  # type: ignore[no-untyped-def]
            x = self.embed(input_ids)
            for layer in self.layers:
                x = x + layer(x)
            x = self.norm(x)
            return self.head(x)


    class MoEBackbone(nn.Module):  # type: ignore[misc]
        def __init__(self, vocab_size: int, width: int, depth: int, experts: int = 4) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, width)
            self.router = nn.Linear(width, experts)
            self.experts = nn.ModuleList(
                [nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width)) for _ in range(experts)]
            )
            self.depth = depth
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, vocab_size)

        def _dispatch(self, x):  # type: ignore[no-untyped-def]
            weights = self.router(x).softmax(dim=-1)
            out = 0
            for i, expert in enumerate(self.experts):
                out = out + expert(x) * weights[..., i : i + 1]
            return out

        def forward(self, input_ids):  # type: ignore[no-untyped-def]
            x = self.embed(input_ids)
            for _ in range(self.depth):
                x = x + self._dispatch(x)
            x = self.norm(x)
            return self.head(x)


def build_model(spec: ArchitectureSpec, vocab_size: int = 151_936) -> BuiltModel:
    if torch is None or nn is None:
        return BuiltModel(model={"spec": spec.model_dump(mode="json")}, param_count=0)

    first_block = spec.blocks[0]
    width = max(128, first_block.width)
    depth = max(1, first_block.depth)

    if spec.paradigm == "dense":
        model = DenseBackbone(vocab_size=vocab_size, width=width, depth=depth)
    else:
        experts = int(spec.routing.get("experts", 4))
        model = MoEBackbone(vocab_size=vocab_size, width=width, depth=depth, experts=experts)

    count = _count_params(model)
    _ensure_budget(count, spec.param_budget)
    return BuiltModel(model=model, param_count=count)
