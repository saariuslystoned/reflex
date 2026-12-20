"""Base Inference Backend ABC and request/result contracts."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from reflex.contract.actions import Action
from reflex.contract.observer import MAX_OBSERVATION_TOKENS, Observation, serialize_observation
from reflex.contract.safety import SafetyDecision


@dataclass
class InferenceRequest:
    goal: str
    observation: Observation
    serialized_observation: str | None = None
    max_output_tokens: int = 128
    temperature: float = 0.0
    device_spec: dict[str, Any] | None = None
    app_functions: list[dict[str, Any]] | None = None
    # Android NDK AThermal_getThermalHeadroom() scale: 0.0 = cool, 1.0 = thermal throttling
    thermal_headroom: float = 0.25
    metadata: dict[str, Any] = field(default_factory=dict)

    def ensure_serialized(self, max_tokens: int = MAX_OBSERVATION_TOKENS) -> str:
        if self.serialized_observation is not None:
            return self.serialized_observation
        self.serialized_observation = serialize_observation(
            self.observation,
            max_tokens=max_tokens,
            app_functions=self.app_functions,
        )
        return self.serialized_observation


@dataclass
class InferenceResult:
    action: Action
    raw_text: str
    input_tokens: int
    output_tokens: int
    prefill_ms: float
    decode_ms: float
    total_ms: float
    backend_name: str
    device_route: str
    est_energy_mj: float
    thermal_headroom: float
    offline: bool
    mode: str = "deterministic"
    safety_decision: SafetyDecision | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.to_dict(),
            "raw_text": self.raw_text,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "prefill_ms": round(self.prefill_ms, 3),
            "decode_ms": round(self.decode_ms, 3),
            "total_ms": round(self.total_ms, 3),
            "backend_name": self.backend_name,
            "device_route": self.device_route,
            "est_energy_mj": round(self.est_energy_mj, 3),
            "thermal_headroom": round(self.thermal_headroom, 3),
            "offline": self.offline,
            "mode": self.mode,
            "safety_decision": self.safety_decision.to_dict() if self.safety_decision else None,
            "telemetry": dict(self.telemetry),
        }


class InferenceBackend(ABC):
    """Abstract interface shared by Tier-0, llama.cpp SME2, and NativeRuntime Vulkan backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable identifier for this inference backend."""

    @abstractmethod
    def infer(self, request: InferenceRequest) -> InferenceResult:
        """Produce a validated, safety-gated Action and full telemetry for `request`."""

    def health_check(self) -> dict[str, Any]:
        return {"backend": self.name, "ready": True}
