"""Arena runner to pit two Space Duel agents (e.g. agent1 vs agent2) against each other.

Examples:
    python arena.py                                 # watch Agent 1 (Yellow) vs Agent 2 (Red)
    python arena.py --games 5 --swap                # watch 5 games, alternating sides
    python arena.py --games 50 --swap --headless    # fast 50-game benchmark without a window
    python arena.py --yellow agent1 --red agent2/custom_inference.py --red-weights agent2/model.pt
    python arena.py --yellow agent1 --red tracker   # built-in baselines: random, tracker

Controls during Pygame playback:
    Space / Enter   skip to next game
    R               restart current game
    Esc / Q         quit
"""

import argparse
import importlib
import importlib.util
import inspect
import os
import random
from pathlib import Path

from game_engine import (
    BULLET_H, BULLET_W, DIVIDER, FPS, HEIGHT, HUD, LOW_HP, N_MOVES, REPEAT,
    ROUND_TICKS, SHIP_H, SHIP_W, WIDTH, SpaceDuel,
)

SCALE = 8
SCREEN_W, SCREEN_H = round(WIDTH * SCALE), round(HEIGHT * SCALE)
HUD_H = round(HUD * SCALE)
ASSETS = Path(__file__).resolve().parent / "Assets"

YELLOW = (255, 220, 55)
RED = (255, 85, 85)
WHITE = (245, 247, 255)
NAVY = (12, 17, 34)
BG_FALLBACK = (5, 9, 22)


class _RandomBaseline:
    name = "Random"

    def reset(self):
        pass

    def act(self, obs):
        return random.randrange(N_MOVES), bool(obs["agent"]["can_fire"])


class _TrackerBaseline:
    name = "Tracker"

    def reset(self):
        pass

    def act(self, obs):
        dy = obs["opponent"]["position_m"][1] - obs["agent"]["position_m"][1]
        aligned = abs(dy) < (SHIP_H + BULLET_H) / 2
        move = 0 if aligned else (4 if dy > 0 else 3)
        return move, bool(obs["agent"]["can_fire"] and aligned)


class AgentAdapter:
    """Normalize any loaded agent object/function to a consistent (name, reset, act) API."""

    def __init__(self, raw, fallback_name):
        self.raw = raw
        self.name = getattr(raw, "name", fallback_name)
        if callable(getattr(raw, "act", None)):
            self._fn = raw.act
        elif callable(getattr(raw, "select_action", None)):
            self._fn = raw.select_action
        elif callable(raw):
            self._fn = raw
        else:
            raise TypeError(f"Loaded agent '{fallback_name}' has no callable act/select_action/__call__.")

        # Support both act(obs) and act(obs, can_fire).
        sig = inspect.signature(self._fn)
        positional = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        required = [p for p in positional if p.default is inspect.Parameter.empty]
        self._takes_can_fire = len(required) >= 2

    def reset(self):
        reset_fn = getattr(self.raw, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def act(self, obs):
        if self._takes_can_fire:
            action = self._fn(obs, bool(obs["agent"]["can_fire"]))
        else:
            action = self._fn(obs)

        if not isinstance(action, (tuple, list)) or len(action) != 2:
            raise ValueError(f"Agent '{self.name}' returned invalid action {action!r}; expected (move_id, fire).")
        move_id, fire = int(action[0]), bool(action[1])
        if not (0 <= move_id < N_MOVES):
            raise ValueError(f"Agent '{self.name}' returned move_id={move_id}; must be in 0..{N_MOVES - 1}.")
        return move_id, fire


def _call_with_supported_kwargs(fn, **kwargs):
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    filtered = {
        k: v for k, v in kwargs.items()
        if v is not None and (accepts_var_kw or k in sig.parameters)
    }
    return fn(**filtered)


def _import_module(spec: str):
    path = Path(spec)
    if path.suffix == ".py" or path.is_file():
        if not path.is_file():
            raise FileNotFoundError(f"Agent script not found: {path}")
        mod_name = f"_arena_agent_{path.stem}_{abs(hash(path.resolve()))}"
        module_spec = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module

    module = importlib.import_module(spec)
    # If given a package like "agent2", prefer its "inference" submodule when present.
    if hasattr(module, "__path__") and not any(
        hasattr(module, attr) for attr in ("load_agent", "Agent", "act", "select_action")
    ):
        module = importlib.import_module(f"{spec}.inference")
    return module


def load_agent(spec: str, weights_path=None, deterministic=False) -> AgentAdapter:
    """Load an agent from a built-in name, package/module name, or .py path."""
    key = spec.strip().lower()
    if key == "random":
        return AgentAdapter(_RandomBaseline(), "Random")
    if key == "tracker":
        return AgentAdapter(_TrackerBaseline(), "Tracker")

    module = _import_module(spec)
    init_kwargs = {"weights_path": weights_path, "deterministic": deterministic}

    if callable(getattr(module, "load_agent", None)):
        raw = _call_with_supported_kwargs(module.load_agent, **init_kwargs)
    elif isinstance(getattr(module, "Agent", None), type):
        raw = _call_with_supported_kwargs(module.Agent, **init_kwargs)
    elif callable(getattr(module, "act", None)):
        raw = module.act
    elif callable(getattr(module, "select_action", None)):
        raw = module.select_action
    else:
        raise AttributeError(
            f"Module '{spec}' must define load_agent(), Agent, act(), or select_action()."
        )

    fallback = Path(spec).stem if spec.endswith(".py") else spec.split(".")[0]
    return AgentAdapter(raw, fallback)


def _load_visuals(pg):
    bg = pg.Surface((SCREEN_W, SCREEN_H))
    bg.fill(BG_FALLBACK)
    bg_path = ASSETS / "space.png"
    if bg_path.is_file():
        bg = pg.transform.scale(pg.image.load(str(bg_path)).convert(), (SCREEN_W, SCREEN_H))

    sprites = {}
    size = (round(SHIP_W * SCALE), round(SHIP_H * SCALE))
    for side, color, angle in (("yellow", YELLOW, 90), ("red", RED, 270)):
        path = ASSETS / f"spaceship_{side}.png"
        if path.is_file():
            img = pg.image.load(str(path)).convert_alpha()
            sprites[side] = pg.transform.scale(pg.transform.rotate(img, angle), size)
        else:
            surf = pg.Surface(size, pg.SRCALPHA)
            w, h = size
            pts = [(0, 0), (w, h // 2), (0, h), (10, h // 2)] if side == "yellow" else [
                (w, 0), (0, h // 2), (w, h), (w - 10, h // 2)
            ]
            pg.draw.polygon(surf, color, pts)
            sprites[side] = surf
    return bg, sprites


def _draw_frame(pg, screen, bg, sprites, fonts, env, y_name, r_name, game_label):
    font, small_font, big_font = fonts
    screen.blit(bg, (0, 0))
    pg.draw.rect(
        screen, NAVY,
        (round((WIDTH - DIVIDER) / 2 * SCALE), HUD_H, round(DIVIDER * SCALE), SCREEN_H - HUD_H),
    )
    pg.draw.rect(screen, NAVY, (0, 0, SCREEN_W, HUD_H))

    for ship, sprite, color, name in (
        (env.yellow, sprites["yellow"], YELLOW, y_name),
        (env.red, sprites["red"], RED, r_name),
    ):
        screen.blit(sprite, (round(ship.x * SCALE), round(ship.y * SCALE)))
        for bx, by in ship.bullets:
            pg.draw.rect(
                screen, color,
                (round(bx * SCALE), round(by * SCALE), round(BULLET_W * SCALE), round(BULLET_H * SCALE)),
            )
        dmg = " [2x]" if 0 < ship.hp <= LOW_HP else ""
        status = f"{name}  |  HP {ship.hp}{dmg}  Ammo {ship.loaded}/{ship.reserve}"
        if ship.reload_at:
            status += f"  Reload {(ship.reload_at - env.tick) / FPS:.1f}s"
        label = font.render(status, True, color)
        x = 16 if ship is env.yellow else SCREEN_W - label.get_width() - 16
        screen.blit(label, (x, (HUD_H - label.get_height()) // 2))

    remaining = max(0.0, (ROUND_TICKS - env.tick) / FPS)
    center_text = f"{game_label}  {remaining:4.1f}s" if game_label else f"{remaining:4.1f}s"
    timer = font.render(center_text, True, WHITE)
    screen.blit(timer, timer.get_rect(center=(SCREEN_W // 2, HUD_H // 2)))

    if env.done:
        pg.draw.rect(screen, NAVY, (0, SCREEN_H // 2 - 90, SCREEN_W, 180))
        if env.winner == "yellow":
            headline, color = f"{y_name} (Yellow) wins!", YELLOW
        elif env.winner == "red":
            headline, color = f"{r_name} (Red) wins!", RED
        else:
            headline, color = "Draw!", WHITE
        title = big_font.render(headline, True, color)
        detail = font.render(
            f"{env.reason}  |  HP {env.yellow.hp} - {env.red.hp}  |  {env.tick / FPS:.1f}s",
            True, WHITE,
        )
        hint = small_font.render("Space: next   R: replay   Esc: quit", True, (180, 190, 215))
        screen.blit(title, title.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 - 32)))
        screen.blit(detail, detail.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 + 24)))
        screen.blit(hint, hint.get_rect(center=(SCREEN_W // 2, SCREEN_H // 2 + 62)))

    pg.display.flip()


def _poll_action(pg):
    for event in pg.event.get():
        if event.type == pg.QUIT:
            return "quit"
        if event.type == pg.KEYDOWN:
            if event.key in (pg.K_ESCAPE, pg.K_q):
                return "quit"
            if event.key in (pg.K_SPACE, pg.K_RETURN):
                return "next"
            if event.key == pg.K_r:
                return "replay"
    return None


def play_headless(yellow_agent, red_agent, log_seconds=False):
    env = SpaceDuel(log_seconds=log_seconds)
    yellow_agent.reset()
    red_agent.reset()
    y_obs, r_obs = env.reset()
    while not env.done:
        y_act = yellow_agent.act(y_obs)
        r_act = red_agent.act(r_obs)
        (y_obs, r_obs), _, _ = env.step(y_act, r_act)
    return {
        "winner": env.winner,
        "reason": env.reason,
        "yellow_hp": env.yellow.hp,
        "red_hp": env.red.hp,
        "duration_s": env.tick / FPS,
    }


def play_visual(pg, screen, bg, sprites, fonts, clock, yellow_agent, red_agent, game_label, log_seconds=False):
    pg.display.set_caption(f"Space Duel — {yellow_agent.name} (Yellow) vs {red_agent.name} (Red)")
    while True:
        env = SpaceDuel(log_seconds=log_seconds)
        yellow_agent.reset()
        red_agent.reset()
        y_obs, r_obs = env.reset()

        while not env.done:
            cmd = _poll_action(pg)
            if cmd == "quit":
                return None, False
            if cmd == "next":
                return None, True
            if cmd == "replay":
                break

            y_act = yellow_agent.act(y_obs)
            r_act = red_agent.act(r_obs)
            (y_obs, r_obs), _, _ = env.step(y_act, r_act)
            _draw_frame(pg, screen, bg, sprites, fonts, env, yellow_agent.name, red_agent.name, game_label)
            clock.tick(FPS // REPEAT)
        else:
            result = {
                "winner": env.winner,
                "reason": env.reason,
                "yellow_hp": env.yellow.hp,
                "red_hp": env.red.hp,
                "duration_s": env.tick / FPS,
            }
            for _ in range(int(3.5 * FPS // REPEAT)):
                cmd = _poll_action(pg)
                if cmd == "quit":
                    return result, False
                if cmd == "next":
                    return result, True
                if cmd == "replay":
                    break
                _draw_frame(pg, screen, bg, sprites, fonts, env, yellow_agent.name, red_agent.name, game_label)
                clock.tick(FPS // REPEAT)
            else:
                return result, True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yellow", default="agent1", help="Agent 1 module/package/file or baseline (default: agent1)")
    parser.add_argument("--red", default="agent2", help="Agent 2 module/package/file or baseline (default: agent2)")
    parser.add_argument("--yellow-weights", default=None, help="Optional checkpoint path for --yellow agent")
    parser.add_argument("--red-weights", default=None, help="Optional checkpoint path for --red agent")
    parser.add_argument("--games", type=int, default=1, help="Number of games to play (default: 1)")
    parser.add_argument("--swap", action="store_true", help="Swap Yellow/Red sides on odd-numbered games")
    parser.add_argument("--headless", action="store_true", help="Run without opening a Pygame window")
    parser.add_argument("--deterministic", action="store_true", help="Use greedy actions if supported by the agent")
    parser.add_argument("--log-seconds", action="store_true", help="Print one JSON observation snapshot per game second")
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be at least 1")
    return args


def main():
    args = parse_args()
    agent_a = load_agent(args.yellow, weights_path=args.yellow_weights, deterministic=args.deterministic)
    agent_b = load_agent(args.red, weights_path=args.red_weights, deterministic=args.deterministic)
    if agent_a.name == agent_b.name:
        agent_a.name = f"{agent_a.name} (A)"
        agent_b.name = f"{agent_b.name} (B)"

    wins = {agent_a.name: 0, agent_b.name: 0, "draw": 0}
    reasons = {}
    played = 0

    pg = screen = bg = sprites = fonts = clock = None
    if not args.headless:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame as pg
        pg.display.init()
        pg.font.init()
        screen = pg.display.set_mode((SCREEN_W, SCREEN_H))
        fonts = pg.font.Font(None, 28), pg.font.Font(None, 24), pg.font.Font(None, 64)
        bg, sprites = _load_visuals(pg)
        clock = pg.time.Clock()

    try:
        for i in range(args.games):
            swapped = args.swap and (i % 2 == 1)
            y_agent, r_agent = (agent_b, agent_a) if swapped else (agent_a, agent_b)
            label = f"[{i + 1}/{args.games}]" if args.games > 1 else ""

            if args.headless:
                result, keep_going = play_headless(y_agent, r_agent, log_seconds=args.log_seconds), True
            else:
                result, keep_going = play_visual(
                    pg, screen, bg, sprites, fonts, clock, y_agent, r_agent, label, log_seconds=args.log_seconds
                )

            if result is not None:
                played += 1
                winner_name = (
                    y_agent.name if result["winner"] == "yellow"
                    else r_agent.name if result["winner"] == "red"
                    else "draw"
                )
                wins[winner_name] += 1
                reasons[result["reason"]] = reasons.get(result["reason"], 0) + 1
                prefix = f"{label} " if label else ""
                print(
                    f"{prefix}{y_agent.name} (Y) vs {r_agent.name} (R) -> "
                    f"{winner_name} ({result['reason']}) | "
                    f"HP {result['yellow_hp']}-{result['red_hp']} | {result['duration_s']:.1f}s"
                )

            if not keep_going:
                break
    finally:
        if pg is not None:
            pg.quit()

    if played > 1:
        print("\n=== Match Summary ===")
        for name in (agent_a.name, agent_b.name):
            w = wins[name]
            print(f"  {name:30s} {w:3d}/{played} ({100 * w / played:5.1f}%)")
        print(f"  {'Draws':30s} {wins['draw']:3d}/{played}")
        print("  Endings:", ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))


if __name__ == "__main__":
    main()
