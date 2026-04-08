"""
================================================================================
server/app.py — CemFormer-X OpenEnv Environment Server
================================================================================
FastAPI server implementing the OpenEnv HTTP interface for the CemFormer-X
reinforcement learning environment.

Endpoints:
  GET  /health        — liveness probe
  GET  /metadata      — environment metadata
  GET  /schema        — action/observation/state JSON schemas
  POST /reset         — start a new episode
  POST /step          — advance one timestep
  GET  /state         — current episode state
  POST /mcp           — MCP JSON-RPC endpoint

Run locally (without Docker):
  uv run server
  OR
  python -m cemformer.server.app
================================================================================
"""

import json
import uuid
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class CemFormerAction(BaseModel):
    """Control action for cement kiln optimization."""
    kiln_speed: float = 3.5          # RPM  [2.0 – 5.0]
    feed_rate: float = 125.0         # t/h  [50 – 200]
    coal_ratio: float = 0.20         # frac [0.05 – 0.35]
    waste_ratio: float = 0.05        # frac [0.00 – 0.15]
    primary_air_flow: float = 200.0  # m³/min [100 – 300]
    tertiary_air_flow: float = 100.0 # m³/min [50 – 150]
    alpha: float = 0.5               # cost-CO2 trade-off [0 – 1]


class CemFormerObservation(BaseModel):
    """Observation returned after reset / step."""
    kiln_temp: float
    c3s_pct: float
    co2_kg_per_tonne: float
    cost_usd_per_tonne: float
    clinker_inventory_ton: float
    step: int
    done: bool
    message: str = ""


class EpisodeState(BaseModel):
    """Episode bookkeeping info."""
    episode_id: str
    step_count: int
    max_steps: int
    alpha: float


class StepResult(BaseModel):
    observation: CemFormerObservation
    reward: float
    done: bool
    info: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Minimal kiln simulation (deterministic for reproducibility)
# ---------------------------------------------------------------------------

class _KilnSim:
    """Lightweight kiln step simulator (no heavy ML models required)."""

    MAX_STEPS = 100

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.step_no = 0
        self.episode_id = str(uuid.uuid4())
        self.kiln_temp = 1450.0
        self.clinker_inventory = 2500.0
        self.alpha = 0.5

    def reset(self, alpha: float = 0.5) -> tuple[EpisodeState, CemFormerObservation]:
        self._reset()
        self.alpha = alpha
        state = EpisodeState(
            episode_id=self.episode_id,
            step_count=0,
            max_steps=self.MAX_STEPS,
            alpha=self.alpha,
        )
        obs = self._observe(done=False)
        return state, obs

    def step(self, action: CemFormerAction) -> StepResult:
        self.step_no += 1
        # Simplified physics model
        dt = 1.0  # minute timestep
        heat_input = action.feed_rate * action.coal_ratio * 28.0  # MJ
        self.kiln_temp = min(
            1500.0, max(1400.0, self.kiln_temp + (heat_input - 5600.0) * 0.001)
        )
        c3s = 65.0 + (self.kiln_temp - 1450.0) * 0.4
        co2 = 507.0 + action.feed_rate * action.coal_ratio * 2.42
        cost = 45.0 + action.feed_rate * 0.05 + action.coal_ratio * 55.0
        self.clinker_inventory = max(
            500.0, min(5000.0, self.clinker_inventory + action.feed_rate * dt - 60.0)
        )
        quality_ok = c3s >= 62.0
        reward = (
            self.alpha * (-co2 / 600.0) + (1 - self.alpha) * (-cost / 50.0)
        )
        if not quality_ok:
            reward -= 5.0
        done = self.step_no >= self.MAX_STEPS
        return StepResult(
            observation=self._observe(done=done),
            reward=float(reward),
            done=done,
            info={"quality_ok": quality_ok, "c3s": c3s},
        )

    def _observe(self, *, done: bool) -> CemFormerObservation:
        c3s = 65.0 + (self.kiln_temp - 1450.0) * 0.4
        co2 = 507.0 + 125.0 * 0.20 * 2.42
        cost = 45.0 + 125.0 * 0.05 + 0.20 * 55.0
        return CemFormerObservation(
            kiln_temp=round(self.kiln_temp, 2),
            c3s_pct=round(c3s, 2),
            co2_kg_per_tonne=round(co2, 2),
            cost_usd_per_tonne=round(cost, 2),
            clinker_inventory_ton=round(self.clinker_inventory, 1),
            step=self.step_no,
            done=done,
        )

    def state(self) -> EpisodeState:
        return EpisodeState(
            episode_id=self.episode_id,
            step_count=self.step_no,
            max_steps=self.MAX_STEPS,
            alpha=self.alpha,
        )


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

_sim = _KilnSim()

app = FastAPI(
    title="CemFormer-X OpenEnv",
    description=(
        "OpenEnv-compatible RL environment for low-carbon cement production. "
        "Optimises OPC kiln controls for quality, cost, and CO2."
    ),
    version="1.0.0",
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/metadata")
async def metadata() -> dict[str, str]:
    return {
        "name": "cemformer",
        "description": (
            "CemFormer-X RL environment for cement kiln optimisation. "
            "Actions control kiln speed, feed rate, fuel ratios, and air flow. "
            "Rewards balance C3S quality, CO2 emissions, and operational cost."
        ),
        "version": "1.0.0",
        "author": "OPC Optimization Team",
    }


@app.get("/schema")
async def schema() -> dict[str, Any]:
    return {
        "action": CemFormerAction.model_json_schema(),
        "observation": CemFormerObservation.model_json_schema(),
        "state": EpisodeState.model_json_schema(),
    }


@app.post("/reset")
async def reset(body: dict[str, Any] | None = None) -> dict[str, Any]:
    alpha = float((body or {}).get("alpha", 0.5))
    state, obs = _sim.reset(alpha=alpha)
    return {
        "episode_id": state.episode_id,
        "observation": obs.model_dump(),
        "state": state.model_dump(),
    }


@app.post("/step")
async def step(action: CemFormerAction) -> dict[str, Any]:
    result = _sim.step(action)
    return result.model_dump()


@app.get("/state")
async def state() -> dict[str, Any]:
    return _sim.state().model_dump()


@app.post("/mcp")
async def mcp(body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Minimal MCP JSON-RPC 2.0 endpoint."""
    payload = body or {}
    method = payload.get("method", "")
    req_id = payload.get("id", 1)

    if method == "tools/list":
        result: Any = {
            "tools": [
                {"name": "reset", "description": "Reset the kiln simulation episode"},
                {"name": "step", "description": "Advance the kiln by one timestep with given action"},
                {"name": "state", "description": "Return current episode state"},
            ]
        }
    elif method == "tools/call":
        tool_name = (payload.get("params") or {}).get("name", "")
        if tool_name == "reset":
            _, obs = _sim.reset()
            result = {"content": [{"type": "text", "text": json.dumps(obs.model_dump())}]}
        elif tool_name == "state":
            result = {"content": [{"type": "text", "text": json.dumps(_sim.state().model_dump())}]}
        else:
            result = {"content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}]}
    elif method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "cemformer", "version": "1.0.0"},
        }
    else:
        result = {"message": f"Unknown method: {method}"}

    return {"jsonrpc": "2.0", "id": req_id, "result": result}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Start the CemFormer-X OpenEnv server."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
