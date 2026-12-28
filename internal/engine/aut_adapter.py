"""Native residual projection between AuT and the frozen 15B backbone."""
import torch
import torch.nn as nn
from transformers.activations import ACT2FN


def _activation_module(name: str) -> nn.Module:
    if name in {"gelu", "gelu_python", "gelu_new", "gelu_pytorch_tanh"}:
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name in ACT2FN:

        class FunctionalActivation(nn.Module):
            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                return ACT2FN[name](hidden_states)

        return FunctionalActivation()
    return nn.GELU()


class AuTAdapter(nn.Module):
    """LayerNorm + MLP residual audio adapter with identity initialization."""

    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 2048,
        activation: str = "gelu",
        residual: bool = True,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.residual = bool(residual)
        self.zero_init = bool(zero_init)
        self.norm = nn.LayerNorm(self.hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.intermediate_size),
            _activation_module(activation),
            nn.Linear(self.intermediate_size, self.hidden_size),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)
        nn.init.normal_(self.proj[0].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj[0].bias)
        if self.zero_init:
            nn.init.zeros_(self.proj[2].weight)
        else:
            nn.init.normal_(self.proj[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj[2].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        adapted = self.proj(self.norm(features))
        return features + adapted if self.residual else adapted


def _audio_adapter_kwargs(config) -> dict:
    cfg = getattr(config, "audio_adapter_config", None) or {}
    hidden_size = int(cfg.get("hidden_size", config.text_config.hidden_size))
    return {
        "hidden_size": hidden_size,
        "intermediate_size": int(cfg.get("intermediate_size", hidden_size)),
        "activation": str(cfg.get("activation", "gelu")),
        "residual": bool(cfg.get("residual", True)),
        "zero_init": bool(cfg.get("zero_init", True)),
    }
