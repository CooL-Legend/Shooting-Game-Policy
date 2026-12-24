"""Space Duel for two policies. The headless engine uses only the standard library.

    env = SpaceDuel()
    yellow, red = env.reset()
    while not env.done:
        (yellow, red), (y_reward, r_reward), done = env.step((1, True), (0, False))

Each pilot gets a dict. For example, yellow["agent"]["position_m"] and
yellow["opponent"]["velocity_mps"] are pairs. yellow["bullets"] holds every
active shot. One arena unit is one simulated metre. Positions are upper-left
corners in world coordinates. Right is +x and down is +y for both players.
Ship velocity is the displacement over the last decision divided by its
duration in seconds. Total ammo includes the loaded magazine.

Actions are (move_id, fire) relative to the pilot. Each pilot receives its own reward.
Use --watch for Pygame playback and one JSON snapshot per game second.
To log the same snapshots without a window, use SpaceDuel(log_seconds=True).
"""

import json


FPS, REPEAT = 90, 5
ROUND_TICKS = 100 * FPS
MAX_STEPS = ROUND_TICKS // REPEAT
COOLDOWN, RELOAD = FPS // 2, 5 * FPS
COOLDOWN_S, RELOAD_S = COOLDOWN / FPS, RELOAD / FPS
BULLET_STEP = 1  # metres per physics tick
WIDTH, HEIGHT, HUD, DIVIDER = 150, 100, 7, 1.25
SHIP_W, SHIP_H = 5.625, 6.875
BULLET_W, BULLET_H = 1.25, 1.875
X_RANGE = (WIDTH - DIVIDER) / 2 - SHIP_W
Y_RANGE = HEIGHT - HUD - SHIP_H
HP, LOW_HP, MAG, RESERVE = 10, 3, 30, 60
TOTAL_AMMO = MAG + RESERVE
REWARD_ALPHA = 1.0
REWARD_BETA = 1.0
REWARD_LAMBDA = 1.0 / TOTAL_AMMO

# Local (forward, down) displacement per tick. Preserve full speed on both axes.
MOVES = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1),
         (1, -1), (1, 1), (-1, -1), (-1, 1))
N_MOVES = len(MOVES)


class Ship:
    def __init__(self, direction, x):
        self.direction = direction
        self.color = "yellow" if direction == 1 else "red"
        self.x, self.y = x, 37.5
        self.vx = self.vy = 0.0
        self.left = 0 if direction == 1 else (WIDTH + DIVIDER) / 2
        self.hp, self.loaded, self.reserve = HP, MAG, RESERVE
        self.next_shot = self.reload_at = 0
        self.bullets = []  # World coordinates of the upper-left corners.

    def move(self, dx, dy):
        self.x = min(self.left + X_RANGE, max(self.left, self.x + self.direction * dx))
        self.y = min(HEIGHT - SHIP_H, max(HUD, self.y + dy))

    def ready_by(self, tick):
        return self.loaded + self.reserve > 0 and max(self.next_shot, self.reload_at) <= tick

    def weapon(self, tick, fire):
        if self.reload_at and tick >= self.reload_at:
            self.loaded = min(MAG, self.reserve)
            self.reserve -= self.loaded
            self.reload_at = 0
        if fire and self.loaded and tick >= self.next_shot:
            x = self.x + (SHIP_W if self.direction == 1 else -BULLET_W)
            self.bullets.append((x, self.y + (SHIP_H - BULLET_H) / 2))
            self.loaded -= 1
            self.next_shot = tick + COOLDOWN
            if not self.loaded and self.reserve:
                self.reload_at = tick + RELOAD

    def advance(self, target):
        """Advance existing bullets and return damage before either ship loses HP."""
        if not self.bullets:
            return 0
        hits, remaining = 0, []
        for x, y in self.bullets:
            x += self.direction * BULLET_STEP
            if (-BULLET_W < x - target.x < SHIP_W and
                    -BULLET_H < y - target.y < SHIP_H):
                hits += 1
            elif -BULLET_W < x < WIDTH:
                remaining.append((x, y))
        self.bullets = remaining
        return hits * (2 if self.hp <= LOW_HP else 1)

    def snapshot(self, tick, can_fire):
        """Return a dict snapshot of this ship's state and weapon timers.

        Args:
            tick: Current simulation tick (int, 0..ROUND_TICKS).
            can_fire: Whether this ship can fire during the upcoming decision
                step (bool, accounting for mid-step cooldown/reload expiry).

        Returns:
            dict with world-coordinate kinematics, health/double-damage state,
            ammo counts, and separate shooting-cooldown vs. reload timers.
        """
        return {
            "color": self.color,
            "position_m": (self.x, self.y),
            "velocity_mps": (self.vx, self.vy),
            "hp": self.hp,
            "double_damage": 0 < self.hp <= LOW_HP,
            "ammo_in_magazine": self.loaded,
            "reserve_ammo": self.reserve,
            "total_ammo": self.loaded + self.reserve,
            "cooldown_remaining_s": max(0, self.next_shot - tick) / FPS,
            "reload_remaining_s": max(0, self.reload_at - tick) / FPS,
            "can_fire": can_fire,
        }


class SpaceDuel:
    def __init__(self, log_seconds=False):
        self.log_seconds = log_seconds
        self.screen = None
        self.reset()

    def reset(self):
        """Start a round and return (yellow_obs, red_obs) in that order."""
        self.tick = 0
        self.winner = self.reason = None
        self.yellow, self.red = Ship(1, 12.5), Ship(-1, 87.5)
        return self.observations()

    @property
    def done(self):
        return self.reason is not None

    @property
    def can_fire(self):
        """Yellow and Red fire masks for the upcoming action, including mid-action reloads."""
        if self.done:
            return False, False
        last = min(self.tick + REPEAT, ROUND_TICKS - 1)
        return self.yellow.ready_by(last), self.red.ready_by(last)

    def observations(self):
        """Build raw observation dicts for both pilots at the current tick.

        Inputs:
            None. Reads current engine state (`tick`, both ships, active
            bullets, `can_fire`, `winner`, and `reason`).

        Returns:
            tuple[dict, dict]: ``(yellow_obs, red_obs)``, two independent
            pilot-centric views with no padding or bullet filtering. Each
            dict has the schema::

                {
                    "elapsed_s": float,          # seconds since round start (0..100)
                    "time_remaining_s": float,   # seconds left in round (100..0)
                    "agent": ShipSnapshot,       # this pilot's ship state
                    "opponent": ShipSnapshot,    # opposing pilot's ship state
                    "bullets": [                 # every active bullet in the arena
                        {
                            "owner": "yellow" | "red",
                            "position_m": (x, y),       # upper-left corner, metres
                            "velocity_mps": (vx, vy),   # (+90, 0) yellow / (-90, 0) red
                        },
                        ...
                    ],
                    "winner": "yellow" | "red" | "draw" | None,
                    "reason": "knockout" | "timeout" | "ammo" | None,
                }

            Both ``agent`` and ``opponent`` are ``ShipSnapshot`` dicts::

                {
                    "color": "yellow" | "red",
                    "position_m": (x, y),        # upper-left corner, world metres (+x right, +y down)
                    "velocity_mps": (vx, vy),    # actual displacement over last step / dt, m/s
                    "hp": int,                   # current health (0..10); determines win condition
                    "double_damage": bool,       # True when 0 < hp <= LOW_HP (3); bullets deal 2 HP
                    "ammo_in_magazine": int,     # loaded rounds remaining before reload (0..30)
                    "reserve_ammo": int,         # backup rounds not yet loaded (0..60)
                    "total_ammo": int,           # ammo_in_magazine + reserve_ammo (0..90)
                    "cooldown_remaining_s": float,  # per-shot shooting cooldown left (0..0.5 s)
                    "reload_remaining_s": float,    # magazine reload time left (0..5.0 s, distinct from cooldown)
                    "can_fire": bool,            # True if a shot can fire within the next step
                }
        """
        y_ready, r_ready = self.can_fire
        yellow = self.yellow.snapshot(self.tick, y_ready)
        red = self.red.snapshot(self.tick, r_ready)
        bullets = [
            {"owner": ship.color, "position_m": (x, y),
             "velocity_mps": (ship.direction * BULLET_STEP * FPS, 0.0)}
            for ship in (self.yellow, self.red) for x, y in ship.bullets
        ]
        view = {
            "elapsed_s": self.tick / FPS,
            "time_remaining_s": (ROUND_TICKS - self.tick) / FPS,
            "agent": yellow,
            "opponent": red,
            "bullets": bullets,
            "winner": self.winner,
            "reason": self.reason,
        }
        # Keep both views independent if a caller edits its local copy.
        other = dict(view, agent=red.copy(), opponent=yellow.copy(),
                     bullets=[b.copy() for b in bullets])
        return view, other

    # Reward function for the games
    def step(self, yellow_action, red_action):
        """Advance the duel by up to ``REPEAT`` (5) ticks and return the result.

        Args:
            yellow_action: ``(move_id, fire)`` for Yellow, where ``move_id``
                is an int in ``0..8`` indexing ``MOVES`` in pilot-local
                ``(forward, down)`` coordinates and ``fire`` is a bool.
            red_action: ``(move_id, fire)`` for Red in the same pilot-local
                format (forward moves left in world coordinates).

        Returns:
            tuple: ``((yellow_obs, red_obs), (yellow_reward, red_reward), done)``,
            where ``yellow_obs`` and ``red_obs`` follow ``observations()``,
            each pilot's reward is
            ``z + alpha * d_inflicted - beta * d_received - lambda * shots_fired``
            with normalized HP damage (``hp_lost / HP``), ``alpha = beta = 1``,
            ``lambda = 1 / 90``, and terminal reward ``z`` of ``+1/0/-1`` on
            win/draw/loss, and ``done`` is a bool. On termination inspect
            ``winner`` and ``reason``, then call ``reset()``.
        """
        if self.done:
            raise RuntimeError("Round finished. Call reset() before step().")
        ym, yf = yellow_action
        rm, rf = red_action
        if not (0 <= ym < N_MOVES and 0 <= rm < N_MOVES):
            raise ValueError("Move IDs must be in 0..8")
        y_move, r_move = MOVES[ym], MOVES[rm]
        y, r = self.yellow, self.red
        start = self.tick
        yx, yy, rx, ry = y.x, y.y, r.x, r.y
        old_y_hp, old_r_hp = y.hp, r.hp
        old_y_ammo = y.loaded + y.reserve
        old_r_ammo = r.loaded + r.reserve

        for _ in range(REPEAT):
            self.tick += 1
            y.move(*y_move)
            r.move(*r_move)
            to_red, to_yellow = y.advance(r), r.advance(y)
            y.hp = max(0, y.hp - to_yellow)
            r.hp = max(0, r.hp - to_red)

            if not y.hp or not r.hp:
                self.reason = "knockout"
                break
            if self.tick >= ROUND_TICKS:
                self.reason = "timeout"
                break
            y.weapon(self.tick, yf)
            r.weapon(self.tick, rf)
            if y.loaded + y.reserve + r.loaded + r.reserve == 0:
                self.reason = "ammo"
                break

        # Use actual displacement over this step, including clipped movement.
        dt = (self.tick - start) / FPS
        y.vx, y.vy = (y.x - yx) / dt, (y.y - yy) / dt
        r.vx, r.vy = (r.x - rx) / dt, (r.y - ry) / dt
        d_to_red = (old_r_hp - r.hp) / HP
        d_to_yellow = (old_y_hp - y.hp) / HP
        y_shots = old_y_ammo - (y.loaded + y.reserve)
        r_shots = old_r_ammo - (r.loaded + r.reserve)
        lead = y.hp - r.hp
        z_yellow = 0.0
        if self.done:
            self.winner = "yellow" if lead > 0 else "red" if lead < 0 else "draw"
            z_yellow = float((lead > 0) - (lead < 0))
        y_reward = (
            z_yellow
            + REWARD_ALPHA * d_to_red
            - REWARD_BETA * d_to_yellow
            - REWARD_LAMBDA * y_shots
        )
        r_reward = (
            -z_yellow
            + REWARD_ALPHA * d_to_yellow
            - REWARD_BETA * d_to_red
            - REWARD_LAMBDA * r_shots
        )
        views = self.observations()
        if self.log_seconds and self.tick // FPS > start // FPS:
            print(json.dumps(views[0]), flush=True)
        return views, (y_reward, r_reward), self.done

    def render(self):
        """Optional playback at game speed. Return False if the window is closed."""
        import os
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame as pg

        if self.screen is None:
            pg.display.init()
            pg.font.init()
            self.screen = pg.display.set_mode((1200, 800))
            pg.display.set_caption("Space Duel")
            self.font, self.clock = pg.font.Font(None, 32), pg.time.Clock()
        for event in pg.event.get():
            if event.type == pg.QUIT:
                self.close()
                return False

        screen = self.screen
        screen.fill((5, 9, 22))
        pg.draw.rect(screen, (30, 40, 62), (595, 56, 10, 744))
        for ship, color in ((self.yellow, (255, 220, 55)), (self.red, (255, 85, 85))):
            x, y, d = round(8 * ship.x), round(8 * ship.y), ship.direction
            tail = x if d == 1 else x + 45
            points = [(tail, y), (tail + 45*d, y + 27), (tail, y + 55), (tail + 10*d, y + 27)]
            pg.draw.polygon(screen, color, points)
            for bx, by in ship.bullets:
                pg.draw.rect(screen, color, (round(8*bx), round(8*by), 10, 15))
            label = f"HP {ship.hp}    Ammo {ship.loaded}/{ship.reserve}"
            if ship.reload_at:
                label += f"    Reload {(ship.reload_at - self.tick)/FPS:.1f}s"
            status = self.font.render(label, True, color)
            screen.blit(status, (16 if d == 1 else 1184 - status.get_width(), 16))
        title = f"{(ROUND_TICKS - self.tick)/FPS:.1f}s"
        if self.done:
            title = f"{self.winner.upper()}  ({self.reason})"
        clock = self.font.render(title, True, (245, 247, 255))
        screen.blit(clock, clock.get_rect(center=(600, 28)))
        pg.display.flip()
        self.clock.tick(FPS // REPEAT)
        return True

    def close(self):
        if self.screen is not None:
            import pygame as pg
            pg.display.quit()
            self.screen = None


if __name__ == "__main__":
    import random
    import sys

    watch = "--watch" in sys.argv
    env, rng = SpaceDuel(log_seconds=watch), random.Random(42)
    while not env.done:
        env.step((rng.randrange(N_MOVES), True), (rng.randrange(N_MOVES), True))
        if watch and not env.render():
            break
    if env.done:
        print(f"{env.winner} ({env.reason}) | HP {env.yellow.hp}-{env.red.hp} | {env.tick/FPS:.2f}s",
              file=sys.stderr if watch else sys.stdout)
        if env.screen is not None:  # Show the result only during interactive playback.
            for _ in range(5 * FPS // REPEAT):
                if not env.render():
                    break
    env.close()
