"""Judge entry point for the Space Duel aggregate agent.

    agent = load_agent()
    agent.reset()                      # before every round
    move_id, fire = agent.act(obs)     # one pilot observation per decision

Keep duel-agent.pt beside this file, or pass weights_path. Needs torch, numpy
and scipy.
"""

import numpy as np
import torch
from dataclasses import asdict, dataclass
from dataclasses import dataclass
from math import ceil
from operator import index
from pathlib import Path
from scipy.optimize import linprog
from torch import nn
from typing import NamedTuple


N_MOVES = 9
N_ACTIONS = 2 * N_MOVES  # Even indices hold fire, odd indices fire.

_ALL_LEGAL = np.ones(N_ACTIONS, dtype=bool)
_HOLD_FIRE = np.arange(N_ACTIONS) % 2 == 0
_ALL_LEGAL.setflags(write=False)
_HOLD_FIRE.setflags(write=False)


def encode_action(move_id: int, fire: bool) -> int:
    """Map an engine action to its matrix index."""
    move_id = index(move_id)
    if not 0 <= move_id < N_MOVES:
        raise ValueError(f"Move ID must be in 0..{N_MOVES - 1}")
    return 2 * move_id + int(bool(fire))


def decode_action(action: int) -> tuple[int, bool]:
    """Map a matrix index back to an engine action of builtin types."""
    action = index(action)
    if not 0 <= action < N_ACTIONS:
        raise ValueError(f"Action index must be in 0..{N_ACTIONS - 1}")
    return action // 2, bool(action % 2)


def legal_mask(can_fire: bool | None) -> np.ndarray:
    """Mask fire only when it is known to be unavailable. All moves stay legal."""
    return _ALL_LEGAL if can_fire is None or can_fire else _HOLD_FIRE


def observed_masks(obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (own, opponent) masks from one pilot observation."""
    return legal_mask(obs["agent"].get("can_fire")), legal_mask(obs["opponent"].get("can_fire"))


def canonical_action(move_id: int, fire: bool, can_fire: bool | None) -> int:
    """Index of the executed action, folding a trigger pull that cannot fire into a hold."""
    return encode_action(move_id, fire and (can_fire is None or can_fire))


GRID_SHAPE = (4, 20, 30)  # self, opponent, outgoing bullets, incoming bullets
MAX_BULLETS = 4           # nearest shots kept per side in the numerical vector
_SHIP_FEATURES, _BULLET_FEATURES, _GLOBAL_FEATURES = 12, 4, 5
NUMERICAL_SIZE = 2 * _SHIP_FEATURES + _GLOBAL_FEATURES + 2 * MAX_BULLETS * _BULLET_FEATURES


@dataclass(frozen=True)
class GameSpec:
    """Arena geometry and timing, in metres and physics ticks."""

    fps: int
    repeat: int
    round_ticks: int
    cooldown: int
    reload: int
    bullet_step: float
    width: float
    height: float
    hud: float
    divider: float
    ship_w: float
    ship_h: float
    bullet_w: float
    bullet_h: float
    hp: int
    low_hp: int
    mag: int
    reserve: int

    @property
    def total_ammo(self) -> int:
        return self.mag + self.reserve

    @property
    def x_range(self) -> float:
        return (self.width - self.divider) / 2 - self.ship_w

    @property
    def y_range(self) -> float:
        return self.height - self.hud - self.ship_h

    @property
    def max_live_bullets(self) -> int:
        return ceil((self.width + self.bullet_w) / (self.bullet_step * self.cooldown))

    def to_dict(self) -> dict:
        return asdict(self)


def local_x(spec: GameSpec, x: float, object_width: float, mirrored: bool) -> float:
    """Upper-left x in the pilot's frame."""
    return spec.width - x - object_width if mirrored else x


class StateEncoder:
    """Stateful per pilot and per match, because velocity needs the last position."""

    def __init__(self, spec: GameSpec):
        self.spec = spec
        self.reset()

    def reset(self) -> None:
        self._last = None
        self._decisions = 0

    def _ticks_left(self, obs: dict) -> float:
        spec = self.spec
        if obs.get("time_remaining_s") is not None:
            return obs["time_remaining_s"] * spec.fps
        if obs.get("elapsed_s") is not None:
            return spec.round_ticks - obs["elapsed_s"] * spec.fps
        return max(0, spec.round_ticks - self._decisions * spec.repeat)

    def encode(self, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return float32 (NUMERICAL_SIZE,) and uint8 GRID_SHAPE arrays."""
        spec = self.spec
        own, opponent = obs["agent"], obs["opponent"]
        mirrored = own["color"] == "red"
        ticks_left = self._ticks_left(obs)
        grid = np.zeros(GRID_SHAPE, dtype=np.uint8)
        _, rows, cols = GRID_SHAPE
        cell_w, cell_h = spec.width / cols, spec.height / rows

        def mark(channel, x, y, w, h):
            left, top = max(0, int(x // cell_w)), max(0, int(y // cell_h))
            grid[channel, top:max(top + 1, ceil((y + h) / cell_h)),
                 left:max(left + 1, ceil((x + w) / cell_w))] = 1

        positions = []
        for channel, ship in enumerate((own, opponent)):
            x, y = ship["position_m"]
            x = local_x(spec, x, spec.ship_w, mirrored)
            positions.append((x, y))
            mark(channel, x, y, spec.ship_w, spec.ship_h)

        velocities = ((0.0, 0.0), (0.0, 0.0))
        if self._last is not None:
            last_positions, last_ticks = self._last
            elapsed = last_ticks - ticks_left
            if elapsed > 0:
                velocities = tuple(((x - px) / elapsed, (y - py) / elapsed)
                                   for (x, y), (px, py) in zip(positions, last_positions))
        self._last = (positions, ticks_left)
        self._decisions += 1

        features = []
        for ship, (x, y), (vx, vy) in zip((own, opponent), positions, velocities):
            loaded, reserve = ship["ammo_in_magazine"], ship["reserve_ammo"]
            can_fire = ship.get("can_fire")
            features += (
                x / spec.width, (y - spec.hud) / spec.y_range, vx, vy,
                ship["hp"] / spec.hp, float(0 < ship["hp"] <= spec.low_hp),
                loaded / spec.mag, reserve / spec.reserve,
                (loaded + reserve) / spec.total_ammo,
                ship.get("cooldown_remaining_s", 0.0) * spec.fps / spec.cooldown,
                ship.get("reload_remaining_s", 0.0) * spec.fps / spec.reload,
                1.0 if can_fire is None else float(can_fire),
            )

        (own_x, own_y), (opp_x, opp_y) = positions
        reach = spec.ship_h + spec.bullet_h
        dy = opp_y - own_y
        features += (
            (opp_x - own_x) / spec.width, dy / spec.height, max(-1.0, min(1.0, dy / (2 * reach))),
            (own["hp"] - opponent["hp"]) / spec.hp, ticks_left / spec.round_ticks,
        )

        shots = ([], [])  # (outgoing, incoming), as offsets between centres.
        for bullet in obs["bullets"]:
            incoming = bullet["owner"] != own["color"]
            x, y = bullet["position_m"]
            x = local_x(spec, x, spec.bullet_w, mirrored)
            mark(2 + incoming, x, y, spec.bullet_w, spec.bullet_h)
            target_x, target_y = positions[0] if incoming else positions[1]
            gap = (x + spec.bullet_w / 2) - (target_x + spec.ship_w / 2)
            if not incoming:
                gap = -gap
            if gap > -(spec.ship_w + spec.bullet_w) / 2:  # Has not passed its target.
                shots[incoming].append(
                    (gap, (y + spec.bullet_h / 2) - (target_y + spec.ship_h / 2)))
        for side in shots:
            side.sort()
            for gap, offset in side[:MAX_BULLETS]:
                features += (gap / spec.width, offset / spec.height,
                             max(-1.0, min(1.0, offset / (2 * reach))), 1.0)
            features += (0.0,) * (_BULLET_FEATURES * (MAX_BULLETS - len(side)))

        return np.array(features, dtype=np.float32), grid


@dataclass(frozen=True)
class GameSolution:
    policy: np.ndarray            # Row probabilities over every action, zero if illegal.
    value: float                  # Payoff the policy guarantees on the legal submatrix.
    gap: float | None = None      # max(Q @ q) - min(Q.T @ p), with diagnostics only.
    opponent: np.ndarray | None = None  # Column probabilities, with diagnostics only.
    fallback: str | None = None   # Why the LP was not used, if it was not.


def pure_maximin(matrix: np.ndarray) -> tuple[int, float]:
    """Row with the best worst case. Non-finite entries count as the worst payoff."""
    finite = np.isfinite(matrix)
    floor = matrix[finite].min() - 1.0 if finite.any() else 0.0
    worst = np.where(finite, matrix, floor).min(axis=1)
    row = int(worst.argmax())
    return row, float(worst[row])


def solve_matrix_game(payoff, row_mask=None, column_mask=None,
                      diagnostics: bool = False) -> GameSolution:
    """Solve max v subject to Q.T @ p >= v, sum(p) = 1, p >= 0 on the legal submatrix.

    If the matrix is not finite or HiGHS does not succeed, the result is the
    legal pure maximin row and `fallback` holds the reason.
    """
    payoff = np.asarray(payoff, dtype=np.float64)
    n_rows, n_columns = payoff.shape
    rows = np.arange(n_rows) if row_mask is None else np.flatnonzero(row_mask)
    columns = np.arange(n_columns) if column_mask is None else np.flatnonzero(column_mask)
    if not len(rows) or not len(columns):
        raise ValueError("Each player needs at least one legal action")
    q = payoff[np.ix_(rows, columns)]

    problem = None
    if not np.isfinite(q).all():
        problem = "non-finite payoff"
    else:
        try:
            result = linprog(
                np.append(np.zeros(len(rows)), -1.0),
                A_ub=np.column_stack((-q.T, np.ones(len(columns)))), b_ub=np.zeros(len(columns)),
                A_eq=np.append(np.ones(len(rows)), 0.0)[None], b_eq=np.ones(1),
                bounds=[(0, None)] * len(rows) + [(None, None)], method="highs",
            )
        except ValueError as error:
            problem = str(error)
        else:
            if not result.success:
                problem = result.message
            else:
                p = np.maximum(result.x[:-1], 0.0)
                if not np.isfinite(p).all() or p.sum() <= 0:
                    problem = "invalid probabilities"

    policy = np.zeros(n_rows)
    if problem is not None:
        row, value = pure_maximin(q)
        policy[rows[row]] = 1.0
        return GameSolution(policy, value, fallback=problem)

    p /= p.sum()
    policy[rows] = p
    value = float((p @ q).min())
    if not diagnostics:
        return GameSolution(policy, value)

    duals = np.maximum(-result.ineqlin.marginals, 0.0)
    opponent = np.zeros(n_columns)
    opponent[columns] = duals / duals.sum()
    gap = float((q @ opponent[columns]).max() - value)
    return GameSolution(policy, value, gap, opponent)


class CNNEncoder(torch.nn.Module):
    """Two pooled convolutions over the occupancy grid."""

    def __init__(self, input_channels, output_dim, input_size=(20, 30)):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(input_channels, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        height, width = input_size
        self.fc = torch.nn.Linear(64 * (height // 4) * (width // 4), output_dim)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        return torch.relu(self.fc(x.flatten(1)))


class MLPEncoder(nn.Sequential):
    """Exact positions, ammo, timers and offsets for the current decision."""

    def __init__(self, input_dim, output_dim):
        super().__init__(
            nn.Linear(input_dim, output_dim), nn.ReLU(),
            nn.Linear(output_dim, output_dim), nn.ReLU(),
        )


class GRUEncoder(nn.Module):
    """Single-layer memory over the numerical input. A None state is a fresh match."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=1, batch_first=True)

    def forward(self, sequence, hidden=None):
        return self.gru(sequence, hidden)


BRANCH_DIM = 64
FEATURE_DIM = 3 * BRANCH_DIM


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNEncoder(GRID_SHAPE[0], BRANCH_DIM, GRID_SHAPE[1:])
        self.mlp = MLPEncoder(NUMERICAL_SIZE, BRANCH_DIM)
        self.gru = GRUEncoder(NUMERICAL_SIZE, BRANCH_DIM)

    def forward(self, numerical, grid, hidden=None):
        """Encode (batch, time, ...) inputs. Return features and the final GRU state."""
        batch, time = numerical.shape[:2]
        spatial = self.cnn(grid.flatten(0, 1).float()).view(batch, time, -1)
        memory, hidden = self.gru(numerical, hidden)
        return torch.cat((spatial, self.mlp(numerical), memory), dim=-1), hidden


EXPERTS = ("defense", "offense", "strategy")
EMBED_DIM = 128


class ExpertHead(nn.Module):
    """Features -> embedding -> 18 x 18 payoff matrix.

    The matrix is a state value plus own-action, opponent-action and interaction
    terms, so one observed joint action also informs its row and column.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(input_dim, EMBED_DIM), nn.ReLU())
        self.value = nn.Linear(EMBED_DIM, 1)
        self.rows = nn.Linear(EMBED_DIM, N_ACTIONS)
        self.columns = nn.Linear(EMBED_DIM, N_ACTIONS)
        self.joint = nn.Linear(EMBED_DIM, N_ACTIONS * N_ACTIONS)
        for layer in (self.value, self.rows, self.columns, self.joint):
            nn.init.orthogonal_(layer.weight, 0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        embedding = self.embed(features)
        payoff = (
            self.value(embedding).unsqueeze(-1)
            + self.rows(embedding).unsqueeze(-1)
            + self.columns(embedding).unsqueeze(-2)
            + self.joint(embedding).unflatten(-1, (N_ACTIONS, N_ACTIONS))
        )
        return payoff, embedding


class ExpertHeads(nn.ModuleList):
    def __init__(self, input_dim):
        super().__init__(ExpertHead(input_dim) for _ in EXPERTS)

    def forward(self, features):
        """Return (..., expert, 18, 18) payoffs and concatenated embeddings."""
        payoffs, embeddings = zip(*(head(features) for head in self))
        return torch.stack(payoffs, dim=-3), torch.cat(embeddings, dim=-1)


class GatingNetwork(nn.Module):
    """State-dependent expert weights. Starts as an equal blend."""

    def __init__(self, input_dim, n_experts, hidden_dim=64):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.logits = nn.Linear(hidden_dim, n_experts)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, features):
        return torch.softmax(self.logits(self.hidden(features)), dim=-1)


POLICIES = (*EXPERTS, "equal", "aggregate")


class NetworkOutput(NamedTuple):
    features: torch.Tensor    # (batch, time, FEATURE_DIM)
    embeddings: torch.Tensor  # (batch, time, experts * EMBED_DIM)
    payoffs: torch.Tensor     # (batch, time, experts, 18, 18)
    hidden: torch.Tensor


class AggregateNetwork(nn.Module):
    def __init__(self, scales=(1.0,) * len(EXPERTS)):
        super().__init__()
        self.backbone = Backbone()
        self.experts = ExpertHeads(FEATURE_DIM)
        self.gate = GatingNetwork(FEATURE_DIM + len(EXPERTS) * EMBED_DIM, len(EXPERTS))
        self.register_buffer("scales", torch.as_tensor(scales, dtype=torch.float32).clone())

    def forward(self, numerical, grid, hidden=None) -> NetworkOutput:
        features, hidden = self.backbone(numerical, grid, hidden)
        payoffs, embeddings = self.experts(features)
        return NetworkOutput(features, embeddings, payoffs, hidden)

    def gate_weights(self, output: NetworkOutput) -> torch.Tensor:
        return self.gate(torch.cat((output.features, output.embeddings), dim=-1))

    def blend(self, payoffs, weights) -> torch.Tensor:
        """Weighted sum of the expert matrices after dividing by fixed scales."""
        return ((weights / self.scales)[..., None, None] * payoffs).sum(dim=-3)

    def policy_matrix(self, output: NetworkOutput, policy: str):
        """Return the matrix a named policy plays, and its gate weights if any."""
        if policy in EXPERTS:
            return output.payoffs[..., EXPERTS.index(policy), :, :], None
        if policy == "equal":
            weights = torch.full_like(output.features[..., :len(EXPERTS)], 1 / len(EXPERTS))
        elif policy == "aggregate":
            weights = self.gate_weights(output)
        else:
            raise ValueError(f"Unknown policy {policy!r}. Choose from {POLICIES}")
        return self.blend(output.payoffs, weights), weights


class AggregateAgent:
    """Plays one seat of one match at a time. Call reset() between matches."""

    name = "Aggregate Duel Agent"

    def __init__(self, network: AggregateNetwork, spec: GameSpec, policy: str = "aggregate",
                 seed: int | None = None, device: str | torch.device = "cpu",
                 diagnostics: bool = False):
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}. Choose from {POLICIES}")
        self.device = torch.device(device)
        self.network = network.to(self.device).eval()
        self.policy = policy
        self.diagnostics = diagnostics
        self.fallbacks = 0
        self.last_inputs = self.last_solution = self.last_gate = None
        self.encoder = StateEncoder(spec)
        self._rng = np.random.default_rng(seed)
        self._hidden = None

    def reset(self) -> None:
        self.encoder.reset()
        self._hidden = None
        self.last_inputs = self.last_solution = self.last_gate = None

    @torch.inference_mode()
    def act(self, obs: dict) -> tuple[int, bool]:
        numerical, grid = self.last_inputs = self.encoder.encode(obs)
        output = self.network(
            torch.from_numpy(numerical).to(self.device)[None, None],
            torch.from_numpy(grid).to(self.device)[None, None],
            self._hidden,
        )
        self._hidden = output.hidden
        matrix, weights = self.network.policy_matrix(output, self.policy)
        self.last_gate = None if weights is None else weights[0, 0].cpu().numpy()
        solution = solve_matrix_game(
            matrix[0, 0].cpu().numpy(), *observed_masks(obs), diagnostics=self.diagnostics)
        self.last_solution = solution
        self.fallbacks += solution.fallback is not None
        return decode_action(self._rng.choice(len(solution.policy), p=solution.policy))


DEFAULT_WEIGHTS = Path(__file__).resolve().with_name("duel-agent.pt")


class DuelAgent(AggregateAgent):
    """Runs each decision on one thread, which is fastest for a network this small.

    The caller's thread setting is restored after every decision.
    """

    def act(self, obs):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return super().act(obs)
        finally:
            torch.set_num_threads(threads)


def load_agent(weights_path=None, *, device="cpu", seed=None, policy=None, **_kwargs):
    """Return an agent with name, reset() and act(obs) -> (move_id, fire)."""
    path = DEFAULT_WEIGHTS if weights_path is None else Path(weights_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Agent weights not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    network = AggregateNetwork()
    network.load_state_dict(payload["network"])
    network.requires_grad_(False)
    return DuelAgent(
        network, GameSpec(**payload["spec"]),
        policy=policy or payload.get("policy", "aggregate"), seed=seed, device=device)
