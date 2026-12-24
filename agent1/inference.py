"""Standalone inference module for Agent 1 (61-dim REINFORCE Space Duel policy).

Implements the standard agent interface expected by ``arena.py``:
    - ``Agent`` class with ``act(obs) -> (move_id, fire)`` and ``reset()``
    - ``load_agent(weights_path=None, deterministic=False, device="cpu")``

Weight lookup order when ``weights_path`` is omitted:
    1. ``agent1/duel.pt`` (next to this file, for portable sharing)
    2. ``duel.pt`` in the repository root
"""

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

# Allow running ``python agent1/inference.py`` directly from any working directory.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from game_engine import (  # noqa: E402
    BULLET_STEP, BULLET_W, COOLDOWN, FPS, HEIGHT, HP, MAG, N_MOVES, RELOAD,
    RESERVE, ROUND_TICKS, SHIP_W, WIDTH,
)

# Maximum simultaneous shots per ship, derived from travel distance and fire rate.
SLOTS = math.ceil((WIDTH + BULLET_W) / (BULLET_STEP * COOLDOWN))
OBS_DIM = 1 + 2 * 10 + 2 * SLOTS * 5


class Policy(nn.Module):
    def __init__(self, input_dim=OBS_DIM):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
        )
        self.move = nn.Linear(128, N_MOVES)
        self.fire = nn.Linear(128, 1)

    def encode(self, obs):
        """Encode a SpaceDuel observation dict into a normalized 61-float vector."""
        me = obs["agent"]
        red = me["color"] == "red"

        def motion(obj, width):
            x, y = obj["position_m"]
            vx, vy = obj["velocity_mps"]
            if red:
                x, vx = WIDTH - width - x, -vx
            return x / WIDTH, y / HEIGHT, vx / FPS, vy / FPS

        values = [obs["time_remaining_s"] * FPS / ROUND_TICKS]

        for ship in (me, obs["opponent"]):
            values.extend(motion(ship, SHIP_W))
            values.extend((
                ship["hp"] / HP,
                ship["ammo_in_magazine"] / MAG,
                ship["total_ammo"] / (MAG + RESERVE),
                ship["reload_remaining_s"] * FPS / RELOAD,
                ship["cooldown_remaining_s"] * FPS / COOLDOWN,
                float(ship["can_fire"]),
            ))

        for ship in (me, obs["opponent"]):
            shots = [b for b in obs["bullets"] if b["owner"] == ship["color"]]
            if len(shots) > SLOTS:
                raise ValueError("Bullet count exceeds the policy's physics bound")
            for bullet in shots:
                values.extend(motion(bullet, BULLET_W))
                values.append(1.0)
            values.extend([0.0] * (5 * (SLOTS - len(shots))))

        return values

    def inputs(self, obs):
        """Convert one dict/vector or a batch into a float32 tensor."""
        if isinstance(obs, dict):
            obs = self.encode(obs)
        elif isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], dict):
            obs = np.stack([self.encode(state) for state in obs])
        x = torch.as_tensor(obs, dtype=torch.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.body[0].in_features:
            raise ValueError(
                f"Expected ({self.body[0].in_features},) or a batch of observations, "
                f"got {tuple(x.shape)}"
            )
        return x

    def forward(self, x):
        h = self.body(x)
        move = Categorical(logits=self.move(h))
        fire = Bernoulli(logits=self.fire(h).squeeze(-1))
        return move, fire

    @torch.no_grad()
    def act(self, obs, can_fire, deterministic=False):
        """Return (move_id, fire) for one ship or a list of ships."""
        device = next(self.parameters()).device
        x = self.inputs(obs).to(device)
        move, fire = self(x)
        if deterministic:
            moves = move.logits.argmax(dim=-1)
            shots = (fire.logits >= 0.0) & torch.as_tensor(can_fire, dtype=torch.bool, device=device)
        else:
            moves = move.sample()
            shots = fire.sample().bool() & torch.as_tensor(can_fire, dtype=torch.bool, device=device)
        if x.ndim == 1:
            return int(moves.item()), bool(shots.item())


def _resolve_weights(weights_path=None):
    if weights_path is not None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"Weights file not found: {path}")
        return path

    candidates = (
        Path(__file__).resolve().parent / "agent_1.pt",
        _ROOT / "agent_1.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find Agent 1 weights (duel.pt). Checked: {searched}")


class Agent:
    """Inference wrapper for Agent 1."""

    name = "Agent 1"

    def __init__(self, weights_path=None, deterministic=False, device="cpu"):
        self.weights_path = _resolve_weights(weights_path)
        self.deterministic = deterministic
        self.device = torch.device(device)

        state_dict = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        input_dim = state_dict["body.0.weight"].shape[1]
        self.policy = Policy(input_dim=input_dim).to(self.device)
        self.policy.load_state_dict(state_dict)
        self.policy.eval()

    def reset(self):
        """Called at the start of each match (stateless policy)."""

    @torch.no_grad()
    def act(self, obs):
        """Select ``(move_id, fire)`` from a raw ``SpaceDuel`` observation dict."""
        can_fire = bool(obs["agent"]["can_fire"])
        return self.policy.act(obs, can_fire, deterministic=self.deterministic)

    __call__ = act


def load_agent(weights_path=None, deterministic=False, device="cpu"):
    """Standard entrypoint used by ``arena.py``."""
    return Agent(weights_path=weights_path, deterministic=deterministic, device=device)


if __name__ == "__main__":
    from game_engine import SpaceDuel

    torch.set_num_threads(1)
    agent = load_agent()
    env = SpaceDuel()
    y_obs, r_obs = env.reset()
    y_act, r_act = agent.act(y_obs), agent.act(r_obs)
    print(f"Loaded {agent.name} from {agent.weights_path}")
    print(f"Sample actions -> Yellow: {y_act}, Red: {r_act}")
    assert 0 <= y_act[0] < N_MOVES and isinstance(y_act[1], bool)
    assert 0 <= r_act[0] < N_MOVES and isinstance(r_act[1], bool)
    print("Inference smoke test passed!")
