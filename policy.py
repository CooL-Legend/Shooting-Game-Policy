"""One pilot for either side. Only the policy needs fixed-size inputs."""

import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical

from game_engine import (
    FPS, ROUND_TICKS, COOLDOWN, RELOAD, WIDTH, HEIGHT, SHIP_W, SHIP_H,
    BULLET_W, BULLET_H, BULLET_STEP, HP, MAG, RESERVE, N_MOVES, HUD, X_RANGE, Y_RANGE,
)


# Maximum simultaneous shots per ship, derived from travel distance and fire rate.
SLOTS = math.ceil((WIDTH + BULLET_W) / (BULLET_STEP * COOLDOWN))
OBS_DIM = 1 + 2 * 10 + 2 * SLOTS * 5

class Policy(nn.Module):
    def __init__(self, input_dim=OBS_DIM, legacy=False):
        super().__init__()
        
        # 61 Env Observations --> 2 Decisions
        self.body = nn.Sequential(
            nn.Linear(input_dim, 256)
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
        )
        width = 256
        self.move = nn.Linear(width, N_MOVES)
        self.fire = nn.Linear(width, 1)
    
    def encode(self,obs):
        """
            Time, both ships, then own and opposing shots. Mirror Red only here.

            Encode the game state into a 61-dimensional observation vector.
            (All normalized between 0 and 1)

            Feature layout:
                [0]      : Normalized remaining time
                [1:11]   : Agent features
                [11:21]  : Opponent features
                [21:41]  : Agent's bullets (4 x 5)
                [41:61]  : Opponent's bullets (4 x 5)

            All returned features are dimensionless and normalized.

            Ship features (10 dimensions):
                x / 150, y / 100,
                vx / 90, vy / 90,
                hp / 10,
                magazine_ammo / 30,
                total_ammo / 90,
                reload_time / 5,
                cooldown_time / 0.5,
                can_fire

            Bullet features (5 dimensions per bullet):
                x / 150, y / 100,
                vx / 90, vy / 90,
                presence_mask

            Unused bullet slots are zero-padded.
            Horizontal coordinates and velocities are mirrored for Red.

            Atmax 4 simulataneous shots are done at max according to engine 
            mechanics
        """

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
            values.extend((ship["hp"] / HP, ship["ammo_in_magazine"] / MAG,
                           ship["total_ammo"] / (MAG + RESERVE),
                           ship["reload_remaining_s"] * FPS / RELOAD,
                           ship["cooldown_remaining_s"] * FPS / COOLDOWN, ship["can_fire"]))

        for ship in (me, obs["opponent"]):
            shots = [b for b in obs["bullets"] if b["owner"] == ship["color"]]
            if len(shots) > SLOTS:
                raise ValueError("Bullet count exceeds the policy's physics bound")
            for bullet in shots:
                values.extend(motion(bullet, BULLET_W))
                values.append(1.0)  # this slot contains a real bullet
            values.extend([0.0] * (5 * (SLOTS - len(shots))))
        
        return values

        
    def inputs(self, obs):
        """Use identical features for sampling and for the REINFORCE update."""
        if isinstance(obs, dict):
            obs = self.encode(obs)
        elif isinstance(obs, (list, tuple)) and obs and isinstance(obs[0], dict):
            obs = np.stack([self.encode(state) for state in obs])
        x = torch.as_tensor(obs, dtype=torch.float32)
        if x.ndim not in (1, 2) or x.shape[-1] != self.body[0].in_features:
            raise ValueError(f"Expected ({self.body[0].in_features},) or a batch of observations, got {tuple(x.shape)}")
        return x

    def forward(self, x):
        h = self.body(x)
        move = Categorical(logits=self.move(h))
        fire = Bernoulli(logits=self.fire(h).squeeze(-1))
        return move, fire

    @torch.no_grad()
    def act(self, obs, can_fire):
        """Sample (move_id, fire) for one ship or a list of ships."""
        x = self.inputs(obs)
        move, fire = self(x)
        moves = move.sample()
        shots = fire.sample().bool() & torch.as_tensor(can_fire, dtype=torch.bool)
        if x.ndim == 1:
            return moves.item(), shots.item()
        return list(zip(moves.tolist(), shots.tolist()))

def main():
    from game_engine import SpaceDuel, MOVES

    torch.manual_seed(42)
    env = SpaceDuel()
    policy = Policy().eval()

    initial = env.reset()
    after_shot, _, _ = env.step((0, True), (0, True))

    print("Parameters:", sum(p.numel() for p in policy.parameters()))

    with torch.no_grad():
        for label, observations in [
            ("Initial state", initial),
            ("After both players shoot", after_shot),
        ]:
            # Encode both raw observations into one float32 tensor.
            x = policy.inputs(observations)
            move, fire = policy(x)

            ready = [obs["agent"]["can_fire"] for obs in observations]
            actions = policy.act(observations, ready)

            print(f"\n--- {label} ---")
            print("Input shape:", x.shape)
            print("Yellow input:", x[0])
            print("Movement probabilities:", move.probs)
            print("Shooting probabilities:", fire.probs)
            print("Can fire:", ready)
            print("Sampled actions:", actions)

            assert torch.isfinite(x).all()
            assert x.shape == (2, OBS_DIM)
            assert move.probs.shape == (2, len(MOVES))
            assert fire.probs.shape == (2,)
            assert torch.allclose(move.probs.sum(-1), torch.ones(2))
            assert all(
                0 <= m < len(MOVES) and (not f or c)
                for (m, f), c in zip(actions, ready)
            )
            assert policy.inputs(observations[0]).shape == (OBS_DIM,)
            assert policy.act(observations[0], ready[0])[0] in range(len(MOVES))

    print("\nDiagnostics passed!")


if __name__ == "__main__":
    main()
