"""REINFORCE with a two-phase curriculum for Space Duel.

    python train.py --minutes 120                     # write weights/agent_TrS.pt
    python train.py --watch                           # watch saved policy vs attacker
    python train.py --watch --opponent defender       # watch saved policy vs defender
"""

import argparse
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch

from game_engine import (
    BULLET_H, BULLET_W, HEIGHT, HP, HUD, N_MOVES, SHIP_H, SHIP_W, TOTAL_AMMO,
    SpaceDuel,
)
from policy import Policy


# Hyperparameters
GAMES = 32               # complete games per gradient update (multiple of 16)
EVAL_GAMES = 16          # balanced games per fixed opponent during evaluation
GAMMA = 0.9995           # discount per five-tick decision
LR = 3e-4
ENTROPY = 0.01

# Curriculum & historical self-play settings
PRETRAIN_FRAC = 0.25     # first 25% of training budget: mixed fixed opponents
POOL_SIZE = 5            # rolling historical checkpoint pool
POOL_INTERVAL = 25       # updates between saving a new snapshot to the pool

# TrS --> Training Strategy
run_id = "TrS"
CHECKPOINT = Path(f"weights/agent_{run_id}.pt")


# ---------------------------------------------------------------------------
# Fixed opponents (stateful per game via reset() + act(obs))
# ---------------------------------------------------------------------------

class RandomBot:
    """Sample a movement and hold it for 5-15 decisions; fire with p=0.5 when ready."""

    def __init__(self, min_hold=5, max_hold=15, fire_prob=0.5):
        self.min_hold = min_hold
        self.max_hold = max_hold
        self.fire_prob = fire_prob
        self.reset()

    def reset(self):
        self.move = 0
        self.steps_left = 0

    def act(self, obs):
        if self.steps_left <= 0:
            self.move = random.randrange(N_MOVES)
            self.steps_left = random.randint(self.min_hold, self.max_hold)
        self.steps_left -= 1
        fire = bool(obs["agent"]["can_fire"] and random.random() < self.fire_prob)
        return self.move, fire


class AttackerBot:
    """Vertically track the learner and fire whenever aligned and ready."""

    def reset(self):
        pass

    def act(self, obs):
        dy = obs["opponent"]["position_m"][1] - obs["agent"]["position_m"][1]
        aligned = abs(dy) < (SHIP_H + BULLET_H) / 2
        move = 0 if aligned else (4 if dy > 0 else 3)
        fire = bool(obs["agent"]["can_fire"] and aligned)
        return move, fire


class DefenderBot:
    """Never shoots. Dodges threatening incoming bullets and patrols otherwise."""

    def __init__(self, threat_horizon=65.0, safety_margin=2.5, wall_margin=4.0):
        self.threat_horizon = threat_horizon
        self.safety_margin = safety_margin
        self.wall_margin = wall_margin
        self.reset()

    def reset(self):
        self.patrol_dir = random.choice((-1, 1))

    def act(self, obs):
        me = obs["agent"]
        mx, my = me["position_m"]
        is_yellow = me["color"] == "yellow"
        ship_cy = my + SHIP_H / 2
        danger_band = (SHIP_H + BULLET_H) / 2 + self.safety_margin

        nearest = None
        for bullet in obs["bullets"]:
            if bullet["owner"] == me["color"]:
                continue
            bx, by = bullet["position_m"]
            if is_yellow:
                if bx + BULLET_W <= mx:  # already passed behind Yellow
                    continue
                dx = bx - (mx + SHIP_W)
            else:
                if bx >= mx + SHIP_W:    # already passed behind Red
                    continue
                dx = mx - (bx + BULLET_W)
            if dx > self.threat_horizon:
                continue

            dy = ship_cy - (by + BULLET_H / 2)
            if abs(dy) >= danger_band:
                continue
            if nearest is None or dx < nearest[0]:
                nearest = (dx, by, dy)

        if nearest is not None:
            _, by, dy = nearest
            prefer_down = dy >= 0
            can_clear_down = (by + BULLET_H + 1.0) <= (HEIGHT - SHIP_H)
            can_clear_up = (by - 1.0 - SHIP_H) >= HUD
            if prefer_down:
                go_down = True if (can_clear_down or not can_clear_up) else False
            else:
                go_down = False if (can_clear_up or not can_clear_down) else True
            self.patrol_dir = 1 if go_down else -1
            return (4 if go_down else 3), False

        # No immediate threats: patrol vertically between top and bottom margins.
        if my <= HUD + self.wall_margin:
            self.patrol_dir = 1
        elif my >= HEIGHT - SHIP_H - self.wall_margin:
            self.patrol_dir = -1
        return (4 if self.patrol_dir > 0 else 3), False


# Backwards-compatible batched callables (also imported by watch.py).
def random_bot(obs, can_fire):
    return [(random.randrange(N_MOVES), bool(ready and random.random() < 0.5)) for ready in can_fire]


def tracker(obs, can_fire):
    actions = []
    for state, ready in zip(obs, can_fire):
        dy = state["opponent"]["position_m"][1] - state["agent"]["position_m"][1]
        aligned = abs(dy) < (SHIP_H + BULLET_H) / 2
        move = 0 if aligned else (4 if dy > 0 else 3)
        actions.append((move, bool(ready and aligned)))
    return actions


# ---------------------------------------------------------------------------
# Balanced batch schedules
# ---------------------------------------------------------------------------

def _balanced_entries(category, count, factory):
    """Create ``count`` schedule entries with equal Yellow (0) and Red (1) assignments."""
    if count % 2 != 0:
        raise ValueError(f"Category '{category}' count ({count}) must be even for Yellow/Red balance.")
    entries = []
    for i in range(count):
        entries.append((category, factory(), i % 2))
    return entries


def make_pretrain_schedule(games=GAMES):
    """4:6:6 (Random:Attacker:Defender) scaled to ``games``, balanced Y/R per category."""
    if games % 16 != 0:
        raise ValueError(f"GAMES ({games}) must be a multiple of 16.")
    scale = games // 16
    return (
        _balanced_entries("random", 4 * scale, RandomBot)
        + _balanced_entries("attacker", 6 * scale, AttackerBot)
        + _balanced_entries("defender", 6 * scale, DefenderBot)
    )


def make_selfplay_schedule(pool, games=GAMES):
    """2:2:6:6 (Attacker:Defender:Latest:Older) scaled to ``games``, balanced Y/R per category."""
    if games % 16 != 0:
        raise ValueError(f"GAMES ({games}) must be a multiple of 16.")
    if not pool:
        raise ValueError("Self-play schedule requires at least one frozen policy in pool.")
    scale = games // 16
    latest = pool[-1]
    older_candidates = pool[:-1] if len(pool) > 1 else [latest]

    older_entries = []
    for _ in range(3 * scale):  # each sampled older checkpoint plays 1 Yellow + 1 Red game
        chosen = random.choice(older_candidates)
        older_entries.append(("older", chosen, 0))
        older_entries.append(("older", chosen, 1))

    return (
        _balanced_entries("attacker", 2 * scale, AttackerBot)
        + _balanced_entries("defender", 2 * scale, DefenderBot)
        + _balanced_entries("latest", 6 * scale, lambda: latest)
        + older_entries
    )


def make_eval_schedule(category, factory, games=EVAL_GAMES):
    """Balanced Yellow/Red evaluation schedule against a single opponent category."""
    return _balanced_entries(category, games, factory)


# ---------------------------------------------------------------------------
# Batched rollout, REINFORCE update, evaluation, and training loop
# ---------------------------------------------------------------------------

def play(policy, schedule, watch=False):
    """Run heterogeneous games in parallel, batching forward passes per neural policy.

    Args:
        policy: Live learner ``Policy``.
        schedule: Sequence of ``(category, opponent, learner_side)`` tuples,
            where ``opponent`` is either a frozen ``Policy`` or a bot object
            with ``act(obs)``, and ``learner_side`` is ``0`` (Yellow) or ``1`` (Red).
            For convenience, a single bot/callable is also accepted and expanded
            into ``GAMES`` balanced games.
        watch: Render the game(s) with Pygame and log 1 Hz JSON snapshots.

    Returns:
        (episodes, stats): ``episodes`` is a list of learner trajectories;
        ``stats`` is a list of per-game dicts with ``category``, ``side``,
        ``result``, ``reason``, ``damage_inflicted``, ``damage_taken``, and
        ``shots_fired``.
    """
    if not isinstance(schedule, (list, tuple)):
        schedule = _balanced_entries(getattr(schedule, "__name__", "opponent"), GAMES, lambda: schedule)

    n = len(schedule)
    envs = [SpaceDuel(log_seconds=watch) for _ in range(n)]
    obs = [env.observations() for env in envs]
    episodes = [[] for _ in range(n)]
    stats = [None] * n
    active = list(range(n))

    for _, opp, _ in schedule:
        reset_fn = getattr(opp, "reset", None)
        if callable(reset_fn) and not isinstance(opp, Policy):
            reset_fn()

    while active:
        mine, ready = [], []
        neural_groups = {}  # id(frozen_policy) -> (frozen_policy, [active_positions], [obs], [can_fire])
        replies = [None] * len(active)

        for j, i in enumerate(active):
            _, opp, side = schedule[i]
            own, other = obs[i][side], obs[i][1 - side]
            mine.append(own)
            ready.append(own["agent"]["can_fire"])

            if isinstance(opp, Policy):
                key = id(opp)
                if key not in neural_groups:
                    neural_groups[key] = (opp, [], [], [])
                _, pos_list, opp_obs, opp_ready = neural_groups[key]
                pos_list.append(j)
                opp_obs.append(other)
                opp_ready.append(other["agent"]["can_fire"])
            elif hasattr(opp, "act"):
                replies[j] = opp.act(other)
            else:
                replies[j] = opp([other], [other["agent"]["can_fire"]])[0]

        actions = policy.act(mine, ready)
        for frozen, pos_list, opp_obs, opp_ready in neural_groups.values():
            batched = frozen.act(opp_obs, opp_ready)
            for pos, act in zip(pos_list, batched):
                replies[pos] = act

        for j, i in enumerate(active):
            env = envs[i]
            category, _, side = schedule[i]
            a, b = actions[j], replies[j]
            if side == 0:
                obs[i], (reward, _), done = env.step(a, b)
            else:
                obs[i], (_, reward), done = env.step(b, a)
            episodes[i].append((mine[j], a, ready[j], reward))
            if done:
                own_ship = env.yellow if side == 0 else env.red
                opp_ship = env.red if side == 0 else env.yellow
                color = "yellow" if side == 0 else "red"
                result = "D" if env.winner == "draw" else ("W" if env.winner == color else "L")
                stats[i] = {
                    "category": category,
                    "side": color,
                    "result": result,
                    "reason": env.reason,
                    "damage_inflicted": HP - opp_ship.hp,
                    "damage_taken": HP - own_ship.hp,
                    "shots_fired": TOTAL_AMMO - (own_ship.loaded + own_ship.reserve),
                }
            if watch and not env.render():
                return [], []
        active = [i for i in active if not envs[i].done]

    if watch:
        envs[0].close()
    return episodes, stats


def update(policy, optimizer, episodes):
    # Walk backwards within each game. No reward can spill into another game.
    batch = []
    for episode in episodes:
        G = 0.0
        for state, (move, shot), ready, reward in reversed(episode):
            G = reward + GAMMA * G
            batch.append((state, move, shot, ready, G))

    states, moves, shots, ready, returns = zip(*batch)
    x = policy.inputs(states)
    G = torch.tensor(returns, dtype=torch.float32)
    G = (G - G.mean()) / (G.std(unbiased=False) + 1e-8)

    # Recompute probabilities with gradients, using the same weights that acted.
    move, fire = policy(x)
    # While reloading or cooling down, only movement contributes to the loss.
    mask = torch.tensor(ready, dtype=torch.float32)
    logp = move.log_prob(torch.tensor(moves))
    logp = logp + mask * fire.log_prob(torch.tensor(shots, dtype=torch.float32))
    entropy = move.entropy() + mask * fire.entropy()
    # Positive G reinforces the sampled action. Entropy encourages exploration.
    loss = -(G * logp + ENTROPY * entropy).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    optimizer.step()
    return loss.item(), entropy.mean().item()


def summarize_stats(stats):
    """Aggregate win/draw/loss, KO wins, damage inflicted, shots fired, and efficiency."""
    n = len(stats)
    wins = sum(1 for g in stats if g["result"] == "W")
    draws = sum(1 for g in stats if g["result"] == "D")
    losses = sum(1 for g in stats if g["result"] == "L")
    kos = sum(1 for g in stats if g["result"] == "W" and g["reason"] == "knockout")
    total_dmg = sum(g["damage_inflicted"] for g in stats)
    total_shots = sum(g["shots_fired"] for g in stats)
    return {
        "n": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "kos": kos,
        "avg_dmg": total_dmg / n if n else 0.0,
        "avg_shots": total_shots / n if n else 0.0,
        "dmg_per_shot": total_dmg / total_shots if total_shots else 0.0,
    }


def evaluate(policy, games=EVAL_GAMES):
    """Evaluate against Random, Attacker, and Defender (including damage & ammo efficiency)."""
    suites = (
        ("random", RandomBot),
        ("attacker", AttackerBot),
        ("defender", DefenderBot),
    )
    for name, factory in suites:
        _, stats = play(policy, make_eval_schedule(name, factory, games=games))
        s = summarize_stats(stats)
        print(
            f"  {name:10s}  W/D/L = {s['wins']:2d}/{s['draws']:2d}/{s['losses']:2d}"
            f"  KO = {s['kos']:2d}/{s['n']}"
            f"  avg_dmg = {s['avg_dmg']:4.1f}/{HP}"
            f"  avg_shots = {s['avg_shots']:4.1f}"
            f"  dmg/shot = {s['dmg_per_shot']:.3f}",
            flush=True,
        )


def _format_category_wins(stats, order):
    parts = []
    short = {"random": "rnd", "attacker": "atk", "defender": "def", "latest": "lat", "older": "old"}
    for cat in order:
        group = [g for g in stats if g["category"] == cat]
        if group:
            w = sum(1 for g in group if g["result"] == "W")
            parts.append(f"{short[cat]} {w}/{len(group)}")
    return " ".join(parts)


def train(minutes, checkpoint=CHECKPOINT):
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=LR)
    pool = []
    last_pool_step = None
    step = 0
    start = time.monotonic()

    while time.monotonic() - start < 60 * minutes:
        progress = (time.monotonic() - start) / (60 * minutes)
        if progress < PRETRAIN_FRAC:
            phase = "pretrain"
            schedule = make_pretrain_schedule(GAMES)
            order = ("random", "attacker", "defender")
        else:
            phase = "selfplay"
            if not pool or (step - last_pool_step) >= POOL_INTERVAL:
                frozen = deepcopy(policy).eval().requires_grad_(False)
                pool = (pool + [frozen])[-POOL_SIZE:]
                last_pool_step = step
            schedule = make_selfplay_schedule(pool, GAMES)
            order = ("attacker", "defender", "latest", "older")

        episodes, stats = play(policy, schedule)
        loss, entropy = update(policy, optimizer, episodes)
        step += 1

        if step == 1 or step % 10 == 0:
            summary = summarize_stats(stats)
            breakdown = _format_category_wins(stats, order)
            print(
                f"update {step:5d} [{phase:8s}]  wins {summary['wins']:2d}/{GAMES} ({breakdown})"
                f"  dmg {summary['avg_dmg']:4.1f}  eff {summary['dmg_per_shot']:.3f}"
                f"  loss {loss:+.4f}  ent {entropy:.3f}",
                flush=True,
            )
            torch.save(policy.state_dict(), checkpoint)
        if step % 50 == 0:
            evaluate(policy)

    torch.save(policy.state_dict(), checkpoint)
    print(f"Saved {checkpoint} after {step} updates ({step * GAMES} training games).")
    evaluate(policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=120, help="training budget (default 120)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT, help=f"checkpoint path (default {CHECKPOINT})")
    parser.add_argument("--watch", action="store_true", help="play the saved policy in Pygame")
    parser.add_argument(
        "--opponent",
        choices=("attacker", "defender", "random"),
        default="attacker",
        help="opponent for --watch mode (default attacker)",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)  # tiny CPU network

    if args.watch:
        if not args.checkpoint.exists():
            parser.error(f"Checkpoint not found: {args.checkpoint}. Train first or pass --checkpoint.")
        weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        policy = Policy(input_dim=weights["body.0.weight"].shape[1])
        policy.load_state_dict(weights)
        bot_map = {"attacker": AttackerBot, "defender": DefenderBot, "random": RandomBot}
        _, stats = play(policy.eval(), [(args.opponent, bot_map[args.opponent](), 0)], watch=True)
        if stats:
            g = stats[0]
            eff = g["damage_inflicted"] / g["shots_fired"] if g["shots_fired"] else 0.0
            print(
                f"Learner (Yellow) vs {args.opponent}: {g['result']} ({g['reason']}) | "
                f"dmg {g['damage_inflicted']}/{HP} | shots {g['shots_fired']} | eff {eff:.3f}",
                file=sys.stderr,
            )
    elif args.minutes <= 0:
        parser.error("--minutes must be positive")
    else:
        train(args.minutes, checkpoint=args.checkpoint)
