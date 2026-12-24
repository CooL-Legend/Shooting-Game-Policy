"""Watch Space Duel matches between random, attacker, defender, and trained policies.

    python watch.py                                       # showcase all 4 matchups
    python watch.py policy defender                       # specific Yellow vs Red matchup
    python watch.py policy attacker --checkpoint weights/duel_1.pt

Controls during playback:
    Space / Enter  skip to next match
    R              restart current match
    Esc / Q        quit
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg
import torch

from game_engine import (
    BULLET_H, BULLET_W, DIVIDER, FPS, HEIGHT, HP, HUD, LOW_HP, REPEAT,
    ROUND_TICKS, SHIP_H, SHIP_W, TOTAL_AMMO, WIDTH, SpaceDuel,
)
from policy import Policy
from train import AttackerBot, CHECKPOINT, DefenderBot, RandomBot

SCALE = 8
SCREEN_W, SCREEN_H = round(WIDTH * SCALE), round(HEIGHT * SCALE)
HUD_H = round(HUD * SCALE)
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "Assets"

YELLOW = (255, 220, 55)
RED = (255, 85, 85)
WHITE = (245, 247, 255)
NAVY = (12, 17, 34)
BG_FALLBACK = (5, 9, 22)

ALIASES = {
    "random": "random",
    "attacker": "attacker",
    "targeted": "attacker",
    "tracker": "attacker",
    "defender": "defender",
    "policy": "policy",
    "mine": "policy",
    "trained": "policy",
}
LABELS = {
    "random": "Random",
    "attacker": "Attacker",
    "defender": "Defender",
    "policy": "My Policy",
}
DEFAULT_MATCHUPS = [
    ("random", "attacker"),
    ("policy", "random"),
    ("policy", "attacker"),
    ("policy", "defender"),
]


class _PolicyPilot:
    def __init__(self, net):
        self.net = net

    def reset(self):
        pass

    def act(self, obs):
        return self.net.act(obs, bool(obs["agent"]["can_fire"]))


def resolve_checkpoint(checkpoint: Path | None) -> Path:
    if checkpoint is not None:
        if not checkpoint.is_file():
            raise SystemExit(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    candidates = (
        CHECKPOINT,
        ROOT / "agent2" / "duel-agent.pt",
        ROOT / "weights" / "duel_1.pt",
        ROOT / "weights" / "duel.pt",
        ROOT / "duel.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise SystemExit(f"No trained checkpoint found. Checked: {searched}")


def make_pilot_factories(checkpoint: Path | None, needed: set[str]):
    factories = {
        "random": RandomBot,
        "attacker": AttackerBot,
        "defender": DefenderBot,
    }
    if "policy" in needed:
        ckpt_path = resolve_checkpoint(checkpoint)
        weights = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        net = Policy(input_dim=weights["body.0.weight"].shape[1])
        net.load_state_dict(weights)
        net.eval()
        print(f"Loaded policy weights from {ckpt_path}")
        factories["policy"] = lambda net=net: _PolicyPilot(net)
    return factories


def load_assets():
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


def draw_frame(screen, bg, sprites, fonts, env, y_name, r_name, match_info):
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
    center_text = f"{match_info}  {remaining:4.1f}s" if match_info else f"{remaining:4.1f}s"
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


def poll_action():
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


def run_match(screen, bg, sprites, fonts, clock, y_key, r_key, factories, match_info):
    y_name, r_name = LABELS[y_key], LABELS[r_key]
    pg.display.set_caption(f"Space Duel — {y_name} (Yellow) vs {r_name} (Red)")

    while True:
        y_pilot, r_pilot = factories[y_key](), factories[r_key]()
        y_pilot.reset()
        r_pilot.reset()
        env = SpaceDuel()
        y_obs, r_obs = env.observations()

        while not env.done:
            cmd = poll_action()
            if cmd == "quit":
                return False
            if cmd == "next":
                return True
            if cmd == "replay":
                break

            y_act = y_pilot.act(y_obs)
            r_act = r_pilot.act(r_obs)
            (y_obs, r_obs), _, _ = env.step(y_act, r_act)
            draw_frame(screen, bg, sprites, fonts, env, y_name, r_name, match_info)
            clock.tick(FPS // REPEAT)
        else:
            winner = y_name if env.winner == "yellow" else r_name if env.winner == "red" else "Draw"
            y_shots = TOTAL_AMMO - (env.yellow.loaded + env.yellow.reserve)
            y_dmg = HP - env.red.hp
            y_eff = y_dmg / y_shots if y_shots else 0.0
            prefix = f"{match_info} " if match_info else ""
            print(
                f"{prefix}{y_name} (Y) vs {r_name} (R) -> "
                f"{winner} ({env.reason}) | HP {env.yellow.hp}-{env.red.hp} | "
                f"Y dmg {y_dmg}/{HP} ({y_shots} shots, eff {y_eff:.3f}) | {env.tick / FPS:.1f}s"
            )
            # Pause on the result banner for 3.5 seconds unless the user skips or replays.
            for _ in range(int(3.5 * FPS // REPEAT)):
                cmd = poll_action()
                if cmd == "quit":
                    return False
                if cmd == "next":
                    return True
                if cmd == "replay":
                    break
                draw_frame(screen, bg, sprites, fonts, env, y_name, r_name, match_info)
                clock.tick(FPS // REPEAT)
            else:
                return True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choices = sorted(ALIASES)
    parser.add_argument("yellow", nargs="?", choices=choices, help="Yellow policy (omit for all 4 matchups)")
    parser.add_argument("red", nargs="?", choices=choices, help="Red policy")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=f"path to trained weights (default: {CHECKPOINT}, falling back to weights/duel_1.pt or weights/duel.pt)",
    )
    args = parser.parse_args()
    if bool(args.yellow) != bool(args.red):
        parser.error("Provide both yellow and red policies, or omit both to watch all 4 matchups.")
    return args


def main():
    args = parse_args()
    matchups = [(ALIASES[args.yellow], ALIASES[args.red])] if args.yellow else DEFAULT_MATCHUPS
    needed = {k for pair in matchups for k in pair}
    torch.set_num_threads(1)
    factories = make_pilot_factories(args.checkpoint, needed)

    pg.display.init()
    pg.font.init()
    try:
        screen = pg.display.set_mode((SCREEN_W, SCREEN_H))
        fonts = pg.font.Font(None, 28), pg.font.Font(None, 24), pg.font.Font(None, 64)
        bg, sprites = load_assets()
        clock = pg.time.Clock()
        for idx, (y_key, r_key) in enumerate(matchups, start=1):
            info = f"[{idx}/{len(matchups)}]" if len(matchups) > 1 else ""
            if not run_match(screen, bg, sprites, fonts, clock, y_key, r_key, factories, info):
                break
    finally:
        pg.quit()


if __name__ == "__main__":
    main()
