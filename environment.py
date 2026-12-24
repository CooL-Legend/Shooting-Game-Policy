"""Two-player space duel. Run with Python 3 and pygame installed.

Yellow uses WASD and left Ctrl. Red uses the arrows and right Ctrl.
Tap Ctrl for one shot or hold it to keep firing. Empty magazines reload
automatically. Place the original Assets folder beside this file for art and audio.
"""

import math
from pathlib import Path

import pygame

# The arena is measured in movement steps. One step per frame reproduces
# the original 8-pixel movement at 1200 x 800, for each active axis.
FPS = 90
ARENA_WIDTH, ARENA_HEIGHT = 150, 100
SHIP_SPEED = 1
BULLET_SPEED = 1
SHIP_WIDTH, SHIP_HEIGHT = 5.625, 6.875
BULLET_WIDTH, BULLET_HEIGHT = 1.25, 1.875
DIVIDER_WIDTH = 1.25
HUD_ROWS = 7
START_HEALTH = 10
BULLET_DAMAGE = 1
LOW_HEALTH = 3
TOTAL_AMMO = 90      # per ship, including loaded rounds
MAGAZINE_SIZE = 30
FIRE_RATE = 2      # shots per second
SHOT_INTERVAL_MS = round(1000 / FIRE_RATE)
RELOAD_MS = 5_000
ROUND_MS = 100_000
RESULT_MS = 5_000

ASSETS = Path(__file__).resolve().parent / "Assets"
WIDTH, HEIGHT = 1200, 800  # display only
HUD_HEIGHT = round(HUD_ROWS * HEIGHT / ARENA_HEIGHT)
YELLOW = (255, 220, 55)
RED = (255, 80, 80)
WHITE = (245, 247, 255)
NAVY = (12, 17, 34)


class Ship:
    def __init__(self, direction):
        self.direction = direction  # +1 for Yellow, -1 for Red
        # Positions refer to the upper-left corner in arena units.
        self.position = pygame.Vector2(12.5 if direction == 1 else 87.5, 37.5)
        self.health = START_HEALTH
        self.loaded = min(MAGAZINE_SIZE, TOTAL_AMMO)
        self.reserve = TOTAL_AMMO - self.loaded
        self.next_shot = 0
        self.reload_until = None
        self.bullets = []

    @property
    def ammo(self):
        return self.loaded + self.reserve

    @property
    def damage(self):
        return BULLET_DAMAGE * (2 if self.health <= LOW_HEALTH else 1)

    def move(self, dx, dy):
        left_edge = (ARENA_WIDTH - DIVIDER_WIDTH) / 2
        right_edge = (ARENA_WIDTH + DIVIDER_WIDTH) / 2
        left, right = (0, left_edge) if self.direction == 1 else (right_edge, ARENA_WIDTH)
        x = self.position.x + dx * SHIP_SPEED
        y = self.position.y + dy * SHIP_SPEED
        self.position.x = max(left, min(x, right - SHIP_WIDTH))
        self.position.y = max(HUD_ROWS, min(y, ARENA_HEIGHT - SHIP_HEIGHT))

    def update_weapon(self, now, trigger):
        """Use elapsed round milliseconds. Return True only when a shot fires."""
        if self.reload_until is not None:
            if now < self.reload_until:
                return False
            self.loaded = min(MAGAZINE_SIZE, self.reserve)
            self.reserve -= self.loaded
            self.reload_until = None

        if not trigger or not self.loaded or now < self.next_shot:
            return False

        x = self.position.x + (SHIP_WIDTH if self.direction == 1 else -BULLET_WIDTH)
        y = self.position.y + (SHIP_HEIGHT - BULLET_HEIGHT) / 2
        self.bullets.append(pygame.Vector2(x, y))
        self.loaded -= 1
        self.next_shot = now + SHOT_INTERVAL_MS
        if not self.loaded and self.reserve:
            self.reload_until = now + RELOAD_MS
        return True

    def advance_bullets(self, target):
        hits = 0
        remaining = []
        for bullet in self.bullets:
            bullet.x += self.direction * BULLET_SPEED
            offset = bullet - target.position
            if (-BULLET_WIDTH < offset.x < SHIP_WIDTH
                    and -BULLET_HEIGHT < offset.y < SHIP_HEIGHT):
                hits += 1
            elif -BULLET_WIDTH < bullet.x < ARENA_WIDTH:
                remaining.append(bullet)
        self.bullets = remaining
        return hits


def resolve_hits(yellow, red):
    # Both shooters use their health at impact, before either takes this frame's hits.
    damage_to_red = yellow.advance_bullets(red) * yellow.damage
    damage_to_yellow = red.advance_bullets(yellow) * red.damage
    red.health = max(0, red.health - damage_to_red)
    yellow.health = max(0, yellow.health - damage_to_yellow)
    return bool(damage_to_red or damage_to_yellow)


def round_result(yellow, red, now):
    if yellow.health <= 0 or red.health <= 0:
        reason = "Ship destroyed"
    elif yellow.ammo == red.ammo == 0:
        reason = "Both ships out of ammo"
    elif now >= ROUND_MS:
        reason = "Time's up"
    else:
        return None

    if yellow.health == red.health:
        winner = "Draw!"
    elif yellow.health > red.health:
        winner = "Yellow wins!"
    else:
        winner = "Red wins!"
    return winner, reason


def screen_rect(position, width, height):
    """Convert an arena rectangle to display pixels only for rendering."""
    x, y = position
    sx, sy = WIDTH / ARENA_WIDTH, HEIGHT / ARENA_HEIGHT
    return pygame.Rect(round(x * sx), round(y * sy), round(width * sx), round(height * sy))


def ship_image(name, color, angle):
    path = ASSETS / f"spaceship_{name}.png"
    if path.is_file():
        image = pygame.image.load(str(path)).convert_alpha()
    else:
        # Simple ships keep the game playable without the original image files.
        image = pygame.Surface((55, 45), pygame.SRCALPHA)
        pygame.draw.polygon(image, color, [(0, 0), (27, 9), (54, 0), (27, 44)])
        pygame.draw.ellipse(image, NAVY, (21, 13, 13, 17))
    size = screen_rect((0, 0), SHIP_WIDTH, SHIP_HEIGHT).size
    return pygame.transform.scale(pygame.transform.rotate(image, angle), size)


def load_sound(filename):
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        return pygame.mixer.Sound(str(ASSETS / filename))
    except (pygame.error, OSError):
        return None


def draw_window(screen, background, sprites, fonts, yellow, red, now, result):
    font, large_font = fonts
    screen.blit(background, (0, 0))
    divider = screen_rect(((ARENA_WIDTH - DIVIDER_WIDTH) / 2, 0), DIVIDER_WIDTH, ARENA_HEIGHT)
    pygame.draw.rect(screen, NAVY, divider)
    pygame.draw.rect(screen, NAVY, (0, 0, WIDTH, HUD_HEIGHT))

    for ship, sprite, color in ((yellow, sprites[0], YELLOW), (red, sprites[1], RED)):
        screen.blit(sprite, screen_rect(ship.position, SHIP_WIDTH, SHIP_HEIGHT))
        for bullet in ship.bullets:
            pygame.draw.rect(screen, color, screen_rect(bullet, BULLET_WIDTH, BULLET_HEIGHT))

        status = f"HP {ship.health}   Mag {ship.loaded}   Reserve {ship.reserve}"
        if ship.reload_until is not None:
            status += f"   Reload {math.ceil((ship.reload_until - now) / 1000)}s"
        label = font.render(status, True, color)
        x = 16 if ship is yellow else WIDTH - label.get_width() - 16
        screen.blit(label, (x, (HUD_HEIGHT - label.get_height()) // 2))

    seconds = math.ceil(max(0, ROUND_MS - now) / 1000)
    timer = font.render(f"{seconds // 60}:{seconds % 60:02d}", True, WHITE)
    screen.blit(timer, timer.get_rect(center=(WIDTH // 2, HUD_HEIGHT // 2)))
    if result:
        winner, reason = result
        pygame.draw.rect(screen, NAVY, (0, HEIGHT // 2 - 83, WIDTH, 166))
        title = large_font.render(winner, True, WHITE)
        subtitle = font.render(reason, True, WHITE)
        screen.blit(title, title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 18)))
        screen.blit(subtitle, subtitle.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 42)))
    pygame.display.flip()


def main():
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Space Duel")
    fonts = pygame.font.Font(None, 32), pygame.font.Font(None, 90)
    sprites = ship_image("yellow", YELLOW, 90), ship_image("red", RED, 270)
    background = pygame.Surface((WIDTH, HEIGHT))
    background.fill((4, 7, 18))
    if (ASSETS / "space.png").is_file():
        background = pygame.transform.scale(
            pygame.image.load(str(ASSETS / "space.png")).convert(), (WIDTH, HEIGHT)
        )
    fire_sound = load_sound("Grenade+1.mp3")
    hit_sound = load_sound("Gun+Silencer.mp3")
    clock = pygame.time.Clock()

    while True:
        yellow, red = Ship(1), Ship(-1)
        start = pygame.time.get_ticks()
        now = 0
        result = None
        while result is None:
            clock.tick(FPS)
            pressed = set()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    pressed.add(event.key)

            keys = pygame.key.get_pressed()
            now = min(ROUND_MS, pygame.time.get_ticks() - start)
            yellow.move(keys[pygame.K_d] - keys[pygame.K_a],
                        keys[pygame.K_s] - keys[pygame.K_w])
            red.move(keys[pygame.K_RIGHT] - keys[pygame.K_LEFT],
                     keys[pygame.K_DOWN] - keys[pygame.K_UP])
            if resolve_hits(yellow, red) and hit_sound:
                hit_sound.play()

            # Don't allow another shot after a knockout or the deadline.
            if now < ROUND_MS and yellow.health and red.health:
                for ship, ctrl in ((yellow, pygame.K_LCTRL), (red, pygame.K_RCTRL)):
                    if ship.update_weapon(now, ctrl in pressed or keys[ctrl]) and fire_sound:
                        fire_sound.play()

            result = round_result(yellow, red, now)
            draw_window(screen, background, sprites, fonts, yellow, red, now, result)

        # Show the result for five seconds, then start a fresh round.
        restart_at = pygame.time.get_ticks() + RESULT_MS
        while pygame.time.get_ticks() < restart_at:
            clock.tick(FPS)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()
