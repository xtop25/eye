#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gloom_eye_live.py — интерактивный мрачный глаз из текста (pygame 2 + numpy).

Что на экране:
  • глазное яблоко-сфера: радужка с красными лучами честно «катается» по сфере
    вслед за взглядом, чёрное кольцо лимба, зрачок с бликом, капилляры на склере;
  • ветви сакуры по бокам (ASCII-штрихи / \\ | -), соцветия, ветер и падающие лепестки;
  • облака из «телевизионного снега», глитч-вспышки, расслоение каналов, зерно,
    сканлайны, виньетка, свечение.

Установка:  pip install pygame numpy
Запуск:     python gloom_eye_live.py
            python gloom_eye_live.py --fullscreen --theme 1
            python gloom_eye_live.py --shot eye.png      (кадр в PNG без окна)

Управление (клавиши работают в любой раскладке):
  мышь — взгляд · ЛКМ — вспышка света (зрачок сужается) · ПКМ — глитч · колесо — зрачок
  1 / 2 / TAB  режим ASCII / PIXEL          P  тема палитры
  W / S  зерно          E / D  краснота      R / F  глитч
  T / G  каналы (RGB)   U / J  зрачок        I / K  лепестки
  L  сканлайны   V  виньетка   B  свечение   A  автопилот взгляда
  SPACE  моргнуть   ENTER  глитч-вспышка
  N  новая сцена   X  хаос   C  сброс   H  HUD   F2  скриншот   F11  полный экран   ESC  выход
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import pygame

# ── текстовая сетка ────────────────────────────────────────────────────────
GW, GH = 270, 112            # символов по ширине / высоте
CW, CH = 5, 7                # пикселей на символ
IW, IH = GW * CW, GH * CH    # внутреннее разрешение кадра
UNIT = IH / 2.0              # 1.0 = половина высоты кадра

# ── геометрия глаза (в единицах UNIT от центра глаза) ──────────────────────
EYE_CX, EYE_CY = 0.0, -0.03  # смещение центра глаза от центра кадра
EYE_A = 1.20                 # полуширина разреза
EYE_BT, EYE_BB = 0.57, 0.54  # высота верхнего / нижнего века
LID_POW = 0.58               # 0.5 = эллипс, больше = миндаль
BALL_R = 1.36                # радиус глазного яблока
IRIS_R = 0.74                # радиус радужки
PUPIL_R = 0.27               # радиус зрачка при dilation = 1
YAW_MAX, PITCH_MAX = 0.40, 0.15   # макс. поворот взгляда, рад
A_IRIS = math.asin(IRIS_R / BALL_R)
RING_W = 0.05                # толщина кольца лимба (доля радиуса радужки)
NL = 2048                    # размер таблицы лучей по углу

# ── палитра ────────────────────────────────────────────────────────────────
BG, WHITE, GREY, PINK, BARK, RED, DRED, ACC, CYAN, HAZE = range(10)
PAL_BASE = [
    (6, 5, 8),         # BG    фон
    (240, 236, 232),   # WHITE склера / блик
    (150, 146, 152),   # GREY  тень
    (255, 150, 188),   # PINK  лепестки
    (190, 84, 120),    # BARK  ветви
    (236, 40, 48),     # RED   лучи радужки
    (150, 24, 34),     # DRED  тёмно-красный
    (255, 150, 70),    # ACC   акцент
    (70, 220, 200),    # CYAN  глитч
    (96, 90, 100),     # HAZE  дымка
]
THEMES = [
    ("BLOOD", {}),
    ("SAKURA", {RED: (255, 96, 150), DRED: (170, 40, 96), ACC: (255, 214, 120),
                PINK: (255, 190, 212), BARK: (196, 120, 146)}),
    ("VOID", {RED: (110, 120, 255), DRED: (60, 50, 170), ACC: (120, 240, 255),
              PINK: (176, 196, 255), BARK: (96, 110, 180), CYAN: (255, 80, 160)}),
    ("AMBER", {RED: (255, 150, 30), DRED: (170, 80, 10), ACC: (255, 240, 150),
               PINK: (255, 214, 150), BARK: (170, 120, 80)}),
]
NS = 4                                        # уровней яркости на цвет
SHADES = np.array([1.0, 0.70, 0.45, 0.25], np.float32)


def CS(color, shade=0):
    """Индекс «цвет + яркость» для атласа."""
    return color * NS + shade


# ── символы ────────────────────────────────────────────────────────────────
CHARS = " .,:;'`~-_+*=oxX#%&@$/\\|()!aAbBeEfFhHkKmMnNpPrRsStTuUvVwWyYzZ0123456789"
CI = {c: i for i, c in enumerate(CHARS)}
STATIC_POOL = "#%&@$XxoaAbBeEfFhHkKmMnNpPrRsStTuUwWyYzZ0123456789*+=.:"
RAY_POOL = "#%&@$XMWNB8"
DENSE = "#%&@X*$"
MONO_FONTS = "consolas,dejavusansmono,couriernew,menlo,liberationmono,freemono,monospace"

MODE_NAMES = ["ASCII", "PIXEL"]
DEFAULTS = dict(
    noise=0.30, red=0.90, glitch=0.45, ca=0.55, dilation=1.0, petals=60,
    scanlines=True, vignette=True, bloom=True, auto=True, mode=0, theme=0,
)
# параметр: (мин, макс, шаг)
RANGES = dict(
    noise=(0.0, 1.0, 0.05), red=(0.0, 1.5, 0.05), glitch=(0.0, 1.5, 0.05),
    ca=(0.0, 1.5, 0.05), dilation=(0.6, 1.6, 0.05), petals=(0, 240, 10),
)


def idx(s):
    return np.array([CI[c] for c in s], np.int16)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def value_noise(shape, cells, rng, wrap_x=False):
    h, w = shape
    cy, cx = cells
    cy, cx = max(2, int(cy)), max(2, int(cx))
    g = rng.random((cy + 1, cx + 1), dtype=np.float32)
    if wrap_x:
        g[:, cx] = g[:, 0]
    ys = np.linspace(0, cy, h, endpoint=False, dtype=np.float32)
    xs = np.linspace(0, cx, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    fy = ys - y0
    fy = fy * fy * (3.0 - 2.0 * fy)
    x0 = np.floor(xs).astype(np.int32)
    fx = xs - x0
    fx = fx * fx * (3.0 - 2.0 * fx)
    a, b = g[np.ix_(y0, x0)], g[np.ix_(y0, x0 + 1)]
    c, d = g[np.ix_(y0 + 1, x0)], g[np.ix_(y0 + 1, x0 + 1)]
    top = a * (1.0 - fx) + b * fx
    bot = c * (1.0 - fx) + d * fx
    return (top * (1.0 - fy)[:, None] + bot * fy[:, None]).astype(np.float32)


def fbm(shape, cells, rng, octaves=4, wrap_x=False):
    out = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        out += amp * value_noise(shape, (cells[0] * 2 ** o, cells[1] * 2 ** o), rng, wrap_x)
        tot += amp
        amp *= 0.5
    return out / tot


def dir_char(dx, dy):
    """Символ-штрих по направлению отрезка (ось y вниз)."""
    ax, ay = abs(dx), abs(dy)
    if ax < 0.45 * ay:
        return "|"
    if ay < 0.40 * ax:
        return "-"
    return "/" if dx * dy < 0 else "\\"


# ── статическая сцена: всё, что считается один раз на seed ─────────────────
class Scene:
    BLOSSOMS = {
        0: [["*"], ["o"], ["@"]],
        1: [["@@"], ["*@", "@*"], ["@", "@"]],
        2: [[" @ ", "@:@", " @ "], ["@@@", "@:@"], ["@:@", "@@@"]],
        3: [[" %@% ", "@@:@@", " %@% "], [" @@ ", "@@:@", " @@ "]],
    }

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = int(seed)
        px = (np.arange(GW, dtype=np.float32) + 0.5) * CW
        py = (np.arange(GH, dtype=np.float32) + 0.5) * CH
        self.PX, self.PY = np.meshgrid(px, py)
        self.X = (self.PX - IW / 2) / UNIT - EYE_CX
        self.Y = (self.PY - IH / 2) / UNIT - EYE_CY
        self.rows = np.arange(GH)
        self.cols = np.arange(GW)

        # разрез глаза
        u = np.clip(self.X / EYE_A, -1.0, 1.0)
        prof = (1.0 - u * u) ** LID_POW
        self.absu = np.abs(u)
        self.inside = np.abs(self.X) < EYE_A
        self.inside_wide = np.abs(self.X) < EYE_A + 0.035
        self.top0 = -EYE_BT * prof          # верхнее веко (открыт)
        self.bot0 = EYE_BB * prof           # нижнее веко (открыт)
        self.seam = 0.32 * EYE_BB * prof    # линия смыкания век

        # нормали сферы глазного яблока
        self.nx = self.X / BALL_R
        self.ny = self.Y / BALL_R
        self.nz = np.sqrt(np.clip(1.0 - self.nx ** 2 - self.ny ** 2, 0.0, None))

        self._build_static(rng)
        self._build_rays(rng)
        self._build_vessels(rng)
        self._build_clouds(rng)
        self._build_sakura(rng)

    # «телевизионный снег» склеры и облаков
    def _build_static(self, rng):
        self.pool = idx(STATIC_POOL)
        self.stat_char = self.pool[rng.integers(0, len(self.pool), (GH, GW))]
        r = rng.random((GH, GW))
        self.stat_col = np.where(r < 0.05, PINK, np.where(r < 0.20, GREY, WHITE)).astype(np.int16)
        self.stat_shade = (rng.random((GH, GW)) < 0.22).astype(np.int16)
        self.noise_a = rng.random((GH, GW)).astype(np.float32)
        self.noise_b = rng.random((GH, GW)).astype(np.float32)
        rp = idx(RAY_POOL)
        self.ray_char = rp[rng.integers(0, len(rp), (GH, GW))]

    # лучи радужки: таблица по углу вокруг оси взгляда
    def _build_rays(self, rng):
        nr = int(rng.integers(22, 30))
        spacing = 2.0 * math.pi / nr
        centers = (np.arange(nr) + rng.uniform(-0.28, 0.28, nr)) * spacing - math.pi
        halfw = rng.uniform(0.20, 0.42, nr) * spacing
        lens = np.where(rng.random(nr) < 0.72, 1.0, rng.uniform(0.72, 0.95, nr))
        th = (np.arange(NL) + 0.5) / NL * 2.0 * math.pi - math.pi
        d = np.abs(th[:, None] - centers[None, :])
        d = np.minimum(d, 2.0 * math.pi - d) / halfw[None, :]
        j = np.argmin(d, 1)
        self.ray_d = d[np.arange(NL), j].astype(np.float32)   # <1 — внутри луча
        self.ray_len = lens[j].astype(np.float32)

    # капилляры: закреплены на склере, за взглядом не двигаются
    def _build_vessels(self, rng):
        rank = np.full((GH, GW), 9.0, np.float32)
        vch = np.zeros((GH, GW), np.int16)

        def walk(x, y, ang, length, rk, depth):
            step = 0.012
            n = int(length / step)
            for i in range(n):
                ang += rng.normal(0.0, 0.17)
                dx, dy = math.cos(ang) * step, math.sin(ang) * step
                x += dx
                y += dy
                gx = int(((x + EYE_CX) * UNIT + IW / 2) // CW)
                gy = int(((y + EYE_CY) * UNIT + IH / 2) // CH)
                if 0 <= gx < GW and 0 <= gy < GH and rk < rank[gy, gx]:
                    rank[gy, gx] = rk
                    c = dir_char(dx, dy)
                    vch[gy, gx] = CI["~" if c == "-" and rng.random() < 0.5 else c]
                if depth < 2 and rng.random() < 0.035:
                    walk(x, y, ang + rng.choice((-1.0, 1.0)) * rng.uniform(0.4, 0.9),
                         length * (1.0 - i / n) * 0.7, rk + 0.08, depth + 1)

        for _ in range(20):                      # от уголков к центру
            side = rng.choice((-1.0, 1.0))
            walk(side * EYE_A * rng.uniform(0.80, 0.98), rng.uniform(-0.12, 0.16),
                 (0.0 if side < 0 else math.pi) + rng.uniform(-0.5, 0.5),
                 rng.uniform(0.35, 0.95), rng.random() * 0.9, 0)
        for _ in range(10):                      # от век
            ux = rng.uniform(-0.8, 0.8)
            p = (1.0 - ux * ux) ** LID_POW
            up = rng.random() < 0.5
            y0 = -EYE_BT * p if up else EYE_BB * p
            walk(ux * EYE_A, y0, (math.pi / 2 if up else -math.pi / 2) + rng.uniform(-0.6, 0.6),
                 rng.uniform(0.2, 0.5), 0.2 + rng.random() * 0.9, 0)
        self.vrank, self.vchar = rank, vch

    # облака-«острова» из шума по углам кадра
    def _build_clouds(self, rng):
        gx, gy = self.PX / IW, self.PY / IH

        def blob(bx, by, sx, sy, a=1.0):
            return a * np.exp(-(((gx - bx) / sx) ** 2 + ((gy - by) / sy) ** 2))

        w = (blob(0.19, 0.90, 0.20, 0.15) + blob(0.37, 0.98, 0.14, 0.08, 0.8)
             + blob(0.80, 0.93, 0.17, 0.12) + blob(0.76, 0.13, 0.13, 0.10, 0.95)
             + blob(0.60, 0.06, 0.07, 0.05, 0.6))
        self.cloud_w = (np.clip(w, 0.0, 1.0) * 0.80).astype(np.float32)
        self.cn1 = fbm((GH, GW), (7, 6), rng, 4, wrap_x=True)
        self.cn2 = fbm((GH, GW), (9, 5), rng, 4, wrap_x=True)
        # тёмная «тень» вокруг глаза — облака туда не заходят
        a2 = EYE_A * 1.07
        u2 = np.clip(self.X / a2, -1.0, 1.0)
        p2 = (1.0 - u2 * u2) ** 0.5
        self.cloud_ok = ~((np.abs(self.X) < a2)
                          & (self.Y > -(EYE_BT + 0.10) * p2) & (self.Y < (EYE_BB + 0.20) * p2))
        r = rng.random((GH, GW))
        col = np.where(r < 0.26, PINK, np.where(r < 0.40, GREY, WHITE))
        self.cloud_cs = (col * NS + (rng.random((GH, GW)) < 0.25)).astype(np.int16)
        self.cloud_edge = idx(".:-=~+")[rng.integers(0, 6, (GH, GW))]
        self.row_gap = rng.random((GH, 1)) < 0.30

    # ветви сакуры по бокам
    def _build_sakura(self, rng):
        sch = np.zeros((GH, GW), np.int16)
        scs = np.zeros((GH, GW), np.int16)
        blossoms = []

        def put(x, y, ch, c):
            gx, gy = int(x // CW), int(y // CH)
            if 0 <= gx < GW and 0 <= gy < GH:
                sch[gy, gx] = CI[ch]
                scs[gy, gx] = c

        def corridor(y):   # насколько далеко ствол может уйти к глазу
            return 150.0 + 90.0 * min(1.0, abs(y - IH * 0.49) / (IH * 0.45)) ** 1.5

        def grow(x, y, ang, length, depth, mirror, phase):
            step = 2.5
            n = max(2, int(length / step))
            ax = x
            for i in range(n):
                f = i / n
                if depth == 0:     # ствол: тянется вверх и плавно извивается
                    want = -math.pi / 2 + 0.42 * math.sin(phase + i * step / 95.0)
                    if x < 14.0:
                        want += 0.5
                    if x > corridor(y):
                        want -= 0.5
                    ang += (want - ang) * 0.10 + rng.normal(0.0, 0.035)
                else:              # веточка: слегка загибается вверх
                    ang += (-math.pi / 2 - ang) * 0.012 + rng.normal(0.0, 0.07)
                dx, dy = math.cos(ang) * step, math.sin(ang) * step
                x += dx
                y += dy
                ax = IW - x if mirror else x
                adx = -dx if mirror else dx
                c = CS(BARK, 0 if depth == 0 else 1)
                if rng.random() < 0.12:
                    c = CS(PINK, 1)
                ch = dir_char(adx, dy)
                put(ax, y, ch, c)
                if depth == 0 and f < 0.30:
                    put(ax + CW, y, ch, CS(BARK, 1))
                if depth == 0 and i > 6 and rng.random() < 0.055:
                    grow(x, y, ang + rng.choice((-1.0, 1.0)) * rng.uniform(0.55, 1.15),
                         rng.uniform(38.0, 120.0) * (1.0 - 0.4 * f), 1, mirror, 0.0)
                elif depth == 1 and rng.random() < 0.05:
                    grow(x, y, ang + rng.choice((-1.0, 1.0)) * rng.uniform(0.5, 1.0),
                         rng.uniform(16.0, 44.0), 2, mirror, 0.0)
                if rng.random() < (0.02, 0.12, 0.19)[depth]:
                    size = int(rng.choice((0, 1, 2), p=(0.45, 0.35, 0.20)))
                    blossoms.append((ax + rng.normal(0, 3), y + rng.normal(0, 3), size))
            blossoms.append((ax, y, 1 if depth == 0 else int(rng.choice((2, 3)))))

        for mirror in (False, True):
            grow(rng.uniform(85, 125), IH + 2.0, -math.pi / 2, IH * rng.uniform(0.98, 1.08),
                 0, mirror, rng.uniform(0, 6.28))
            grow(rng.uniform(28, 60), IH + 2.0, -math.pi / 2, IH * rng.uniform(0.60, 0.85),
                 0, mirror, rng.uniform(0, 6.28))

        for bx, by, size in blossoms:
            stamp = self.BLOSSOMS[size][int(rng.integers(0, len(self.BLOSSOMS[size])))]
            h, w = len(stamp), len(stamp[0])
            gx0, gy0 = int(bx // CW) - w // 2, int(by // CH) - h // 2
            base = PINK if rng.random() < 0.78 else WHITE
            for j, line in enumerate(stamp):
                for i, ch in enumerate(line):
                    gx, gy = gx0 + i, gy0 + j
                    if ch == " " or not (0 <= gx < GW and 0 <= gy < GH):
                        continue
                    if ch == ":":
                        c = CS(RED, 0)
                    else:
                        col = base if rng.random() > 0.18 else (WHITE if base == PINK else PINK)
                        c = CS(col, 0 if rng.random() > 0.2 else 1)
                    sch[gy, gx] = CI[ch]
                    scs[gy, gx] = c
            if size >= 2:      # пыльца вокруг крупных соцветий
                for _ in range(int(rng.integers(2, 5))):
                    gx, gy = gx0 + int(rng.integers(-3, w + 3)), gy0 + int(rng.integers(-2, h + 2))
                    if 0 <= gx < GW and 0 <= gy < GH and sch[gy, gx] == 0:
                        sch[gy, gx] = CI[str(rng.choice(list(".,'")))]
                        scs[gy, gx] = CS(PINK, 2)
        self.sak_char, self.sak_cs = sch, scs
        self.sway_w = ((GH - self.rows) / GH) ** 1.3    # у корня не качается


# ── падающие лепестки ──────────────────────────────────────────────────────
class Petals:
    GLYPHS = "*o,'`.+"

    def __init__(self, n, rng):
        self.resize(n, rng)

    def _spawn(self, k, rng, anywhere=False):
        side = rng.random(k) < 0.65
        xs = np.where(rng.random(k) < 0.5, rng.uniform(0, 58, k), rng.uniform(GW - 58, GW, k))
        x = np.where(side, xs, rng.uniform(0, GW, k))
        y = rng.uniform(0, GH, k) if anywhere else rng.uniform(-8, -1, k)
        return x, y

    def resize(self, n, rng):
        self.n = int(n)
        self.x, self.y = self._spawn(self.n, rng, anywhere=True)
        self.vy = rng.uniform(2.0, 6.5, self.n)
        self.ph = rng.uniform(0, 6.28, self.n)
        self.front = rng.random(self.n) < 0.35
        g = idx(self.GLYPHS)
        self.ch = g[rng.integers(0, len(g), self.n)]
        col = np.where(rng.random(self.n) < 0.7, PINK, WHITE)
        self.cs = (col * NS + rng.integers(0, 2, self.n)).astype(np.int16)

    def update(self, dt, t, rng):
        if not self.n:
            return
        wind = 4.5 * math.sin(t * 0.21) + 2.0 * math.sin(t * 0.57 + 1.3)
        self.x += (wind + 3.0 * np.sin(t * 1.9 + self.ph)) * dt
        self.y += self.vy * dt
        dead = (self.y > GH + 1) | (self.x < -12) | (self.x > GW + 12)
        k = int(dead.sum())
        if k:
            self.x[dead], self.y[dead] = self._spawn(k, rng)

    def draw(self, char, cs, front):
        if not self.n:
            return
        ix, iy = self.x.astype(np.intp), self.y.astype(np.intp)
        m = (self.front == front) & (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        char[iy[m], ix[m]] = self.ch[m]
        cs[iy[m], ix[m]] = self.cs[m]


# ── растровые маски символов ───────────────────────────────────────────────
class Glyphs:
    def __init__(self):
        path = pygame.font.match_font(MONO_FONTS)
        size = CH + 4
        font = pygame.font.Font(path, size)
        while size > 5 and font.size("M")[0] > CW:
            size -= 1
            font = pygame.font.Font(path, size)

        def ink(ch, w, h, ox, oy):
            s = pygame.Surface((w, h), 0, 32)
            s.fill((0, 0, 0))
            g = font.render(ch, True, (255, 255, 255))
            s.blit(g, (ox if ox is not None else (w - g.get_width()) // 2, oy))
            return pygame.surfarray.array3d(s)[:, :, 0]

        ref = ink("X", CW * 3, CH * 4, 0, 0)          # вертикальное выравнивание по «X»
        rows = np.nonzero(ref.max(axis=0) > 90)[0]
        y0, y1 = (int(rows[0]), int(rows[-1])) if len(rows) else (0, CH - 1)
        oy = (CH - (y1 - y0 + 1)) // 2 - y0
        masks = np.zeros((len(CHARS), CW, CH), np.float32)
        for i, ch in enumerate(CHARS):
            if ch != " ":
                masks[i] = ink(ch, CW, CH, None, oy)
        self.masks = np.clip(masks / 255.0 * 1.75, 0.0, 1.0)     # (символ, x, y)
        d = self.masks.mean((1, 2))
        self.dens = (d / max(float(d.max()), 1e-6)).astype(np.float32)


# ── приложение ─────────────────────────────────────────────────────────────
class App:
    def __init__(self, seed=7, theme=0, mode=0):
        self.rng = np.random.default_rng(seed + 1)
        self.glyphs = Glyphs()
        self.p = dict(DEFAULTS, theme=theme % len(THEMES), mode=mode % 2)
        self.scene = Scene(seed)
        self.canvas = pygame.Surface((IW, IH), 0, 32)
        self._bloom = pygame.Surface((IW, IH), 0, 32)
        self.t = 0.0
        self.gaze = np.zeros(2)
        self.mouse_target = np.zeros(2)
        self.wander = np.zeros(2)
        self.wander_t = 0.0
        self.sacc = np.zeros(2)
        self.sacc_t = 1.0
        self.idle = 99.0              # секунд без движения мыши
        self.blink_t = -1.0
        self.blink_again = False
        self.next_blink = 2.5
        self.openness = 1.0
        self.pupil = 1.0
        self.flash = 0.0
        self.burst = 0.0
        self.petals = Petals(self.p["petals"], self.rng)
        self.toast = ("", 0.0)
        self.show_hud = True
        self.view = (0, 0, IW, IH)
        self._atlas_theme = -1
        self._grain_level = -1.0
        self._ov_key = None
        self._overlay = None
        prof = (np.exp(-((np.arange(120) - 60) / 24.0) ** 2) * 16).astype(np.uint8)
        self._hum = pygame.Surface((IW, 120), 0, 32)
        pygame.surfarray.blit_array(self._hum, np.repeat(np.repeat(prof[None, :, None], IW, 0), 3, 2))

    # ── действия ──
    def say(self, text):
        self.toast = (text, self.t + 1.6)

    def blink(self):
        if self.blink_t < 0:
            self.blink_t = 0.0
        self.next_blink = float(self.rng.uniform(2.2, 6.5))
        self.blink_again = self.rng.random() < 0.15

    def glitch_burst(self, dur=0.35):
        self.burst = max(self.burst, dur)

    def flash_light(self):
        self.flash = 1.0

    def adjust(self, key, steps):
        lo, hi, st = RANGES[key]
        v = min(hi, max(lo, self.p[key] + steps * st))
        self.p[key] = int(round(v)) if key == "petals" else round(float(v), 3)
        if key == "petals" and self.petals.n != self.p["petals"]:
            self.petals.resize(self.p["petals"], self.rng)

    def new_scene(self, seed=None):
        self.scene = Scene(int(self.rng.integers(0, 99999)) if seed is None else seed)
        self.say(f"scene #{self.scene.seed}")

    def chaos(self):
        r = self.rng
        self.p.update(noise=round(float(r.uniform(0.1, 0.8)), 2), red=round(float(r.uniform(0.3, 1.4)), 2),
                      glitch=round(float(r.uniform(0.0, 1.3)), 2), ca=round(float(r.uniform(0.0, 1.2)), 2),
                      dilation=round(float(r.uniform(0.7, 1.5)), 2), theme=int(r.integers(0, len(THEMES))))
        self.new_scene()
        self.glitch_burst()

    def reset(self):
        keep = dict(mode=self.p["mode"])
        self.p = dict(DEFAULTS, **keep)
        self.petals.resize(self.p["petals"], self.rng)
        self.say("reset")

    def screenshot(self):
        name = time.strftime("gloom_eye_%Y%m%d_%H%M%S.png")
        pygame.image.save(self.canvas, name)
        self.say(f"saved {name}")
        return name

    # ── симуляция ──
    def update(self, dt):
        rng, p = self.rng, self.p
        self.t += dt
        self.idle += dt

        # куда смотреть: мышь или автопилот, если мышь давно не двигалась
        if p["auto"] and self.idle > 3.5:
            self.wander_t -= dt
            if self.wander_t <= 0:
                if rng.random() < 0.28:
                    self.wander = rng.normal(0.0, 0.06, 2)
                else:
                    self.wander = np.array([rng.uniform(-1, 1), rng.uniform(-0.8, 0.8)])
                self.wander_t = float(rng.uniform(0.5, 2.6))
            target = self.wander
        else:
            target = self.mouse_target
        self.sacc_t -= dt
        if self.sacc_t <= 0:                       # микросаккады
            self.sacc = rng.normal(0.0, 0.035, 2)
            self.sacc_t = float(rng.uniform(0.5, 1.8))
        self.sacc *= math.exp(-dt * 3.0)
        self.gaze += (np.clip(target + self.sacc, -1, 1) - self.gaze) * (1.0 - math.exp(-dt * 11.0))

        # моргание: быстро закрылся, медленнее открылся
        self.next_blink -= dt
        if self.next_blink <= 0 and self.blink_t < 0:
            self.blink()
        if self.blink_t >= 0:
            self.blink_t += dt / 0.30
            b = self.blink_t
            if b >= 1.0:
                self.openness = 1.0
                self.blink_t = 0.0 if self.blink_again else -1.0
                self.blink_again = False
            else:
                c = b / 0.38 if b < 0.38 else 1.0 - (b - 0.38) / 0.62
                self.openness = 1.0 - c * c * (3.0 - 2.0 * c)

        # зрачок: «дышит», сужается от вспышки, расширяется в глитче
        self.flash = max(0.0, self.flash - dt / 1.8)
        hippus = 0.035 * math.sin(self.t * 1.1) + 0.02 * math.sin(self.t * 2.7 + 1.0)
        want = p["dilation"] * (1.0 + hippus) * (1.0 - 0.5 * self.flash ** 0.6)
        if self.burst > 0:
            want *= 1.12
        self.pupil += (want - self.pupil) * (1.0 - math.exp(-dt * 7.0))

        # случайные глитч-вспышки
        if self.burst > 0:
            self.burst -= dt
        elif p["glitch"] > 0.02 and rng.random() < dt * (0.10 + 0.40 * p["glitch"]):
            self.burst = float(rng.uniform(0.08, 0.28))

        # мерцание «снега»
        n = int(GW * GH * p["noise"] * min(1.0, dt * 12.0))
        if n:
            sc = self.scene
            sc.stat_char.ravel()[rng.integers(0, GH * GW, n)] = sc.pool[rng.integers(0, len(sc.pool), n)]
        self.petals.update(dt, self.t, rng)

    # ── сборка кадра в символах ──
    def compose(self):
        sc, p, t = self.scene, self.p, self.t
        char = np.zeros((GH, GW), np.int16)
        cs = np.zeros((GH, GW), np.int16)

        # облака
        n = 0.5 * (np.roll(sc.cn1, int(t * 1.6) % GW, 1) + np.roll(sc.cn2, -(int(t * 0.9) % GW), 1))
        val = sc.cloud_w + (n - 0.5) * 1.5
        edge = val < 0.50
        cm = (val > 0.42) & sc.cloud_ok & ~(edge & sc.row_gap)
        char[cm] = np.where(edge, sc.cloud_edge, sc.stat_char)[cm]
        cs[cm] = sc.cloud_cs[cm]

        # сакура, качается на ветру
        sway = np.rint(1.7 * sc.sway_w * np.sin(t * 0.9 + sc.rows * 0.045)).astype(np.intp)
        cols = (sc.cols[None, :] - sway[:, None]) % GW
        sch = sc.sak_char[sc.rows[:, None], cols]
        m = sch > 0
        char[m] = sch[m]
        cs[m] = sc.sak_cs[sc.rows[:, None], cols][m]

        self.petals.draw(char, cs, front=False)

        # веки
        o = self.openness
        Y = sc.Y
        top = sc.seam + (sc.top0 - sc.seam) * o
        bot = sc.seam + (sc.bot0 - sc.seam) * o
        halo = sc.inside_wide & (Y > top - 0.035) & (Y < bot + 0.035)
        char[halo] = 0
        cs[halo] = 0
        eye = sc.inside & (Y > top) & (Y < bot)

        # склера: шум + затенение у век и в уголках
        d_edge = np.minimum(Y - top, bot - Y)
        shade = np.maximum(sc.stat_shade,
                           ((d_edge < 0.085) | (sc.absu > 0.90) | ((Y - top) < 0.14)).astype(np.int16))
        shade[d_edge < 0.032] = 2
        char[eye] = sc.stat_char[eye]
        cs[eye] = (sc.stat_col * NS + shade)[eye]

        vm = eye & (sc.vrank < p["red"] * 0.8)
        char[vm] = sc.vchar[vm]
        cs[vm] = CS(RED, 1)

        # радужка на сфере: угол между нормалью и осью взгляда
        yaw, pitch = self.gaze[0] * YAW_MAX, self.gaze[1] * PITCH_MAX
        sy, cy, sp, cp = math.sin(yaw), math.cos(yaw), math.sin(pitch), math.cos(pitch)
        g0, g1, g2 = sy * cp, sp, cy * cp
        ang = np.arccos(np.clip(sc.nx * g0 + sc.ny * g1 + sc.nz * g2, -1.0, 1.0))
        tt = ang / A_IRIS
        iris = eye & (tt < 1.0)
        th = np.arctan2(-sc.nx * sy * sp + sc.ny * cp - sc.nz * cy * sp, sc.nx * cy - sc.nz * sy)
        li = ((th / (2.0 * math.pi) + 0.5) * NL).astype(np.intp) % NL
        rp = min(0.85, math.asin(min(0.99, PUPIL_R * self.pupil / BALL_R)) / A_IRIS)

        k = 0.45 + 0.45 * p["red"]
        rd = sc.ray_d[li] + (sc.noise_a - 0.5) * 0.32
        ray = iris & (rd < k) & (tt < sc.ray_len[li] + (sc.noise_b - 0.5) * 0.08) & (tt > rp)
        rsh = (rd > k * 0.6).astype(np.int16) + (tt > 0.90)
        rcs = np.where(sc.noise_b < 0.06, CS(WHITE, 0), RED * NS + rsh)
        char[ray] = sc.ray_char[ray]
        cs[ray] = rcs[ray]

        ring = eye & (tt > 1.0 - RING_W) & (tt < 1.012)        # лимб
        char[ring] = 0
        cs[ring] = 0
        collar = eye & (tt <= rp * 1.12)
        char[collar] = CI["@"]
        cs[collar] = CS(DRED, 0)
        pup = eye & (tt <= rp)
        char[pup] = 0
        cs[pup] = 0

        # блик и объём зрачка (свет слева сверху, в экранных координатах)
        rpu = PUPIL_R * self.pupil
        dxp = (sc.X - BALL_R * g0) / rpu
        dyp = (sc.Y - BALL_R * g1) / rpu
        rim = pup & ((dxp * dxp + dyp * dyp) > 0.55) & ((dxp + dyp) > 0.8) & (sc.noise_a < 0.5)
        char[rim] = CI["."]
        cs[rim] = CS(GREY, 2)
        spot = pup & (((dxp - 0.42) ** 2 + (dyp - 0.44) ** 2) < 0.012)
        char[spot] = CI[":"]
        cs[spot] = CS(WHITE, 2)
        v = np.exp(-((dxp + 0.36) ** 2 + (dyp + 0.40) ** 2) / 0.11)
        for thr, ch, c in ((0.10, ".", CS(WHITE, 3)), (0.22, "+", CS(WHITE, 2)),
                           (0.42, "#", CS(WHITE, 1)), (0.65, "@", CS(WHITE, 0))):
            gm = collar & (v > thr)
            char[gm] = CI[ch]
            cs[gm] = c

        if o < 0.97:                                           # кромка века при моргании
            lid = sc.inside & (np.abs(Y - top) < 0.55 * CH / UNIT)
            char[lid] = CI["="]
            cs[lid] = CS(DRED, 0)

        self.petals.draw(char, cs, front=True)
        return char, cs

    def glitch(self, char, cs, dt):
        g, rng = self.p["glitch"], self.rng
        bursting = self.burst > 0
        if g <= 0.02 and not bursting:
            return
        lvl = 0.55 + 0.6 * g if bursting else 0.12 * g
        nb = int(rng.poisson(4 + 6 * g)) if bursting else int(rng.poisson(dt * 6.0 * g))
        max_shift = 2 + int(GW * 0.10 * lvl)
        for _ in range(nb):                                    # сдвиг строк
            y = int(rng.integers(0, GH))
            h = int(rng.integers(1, 2 + int(5 * lvl) + 1))
            dx = int(rng.integers(-max_shift, max_shift + 1))
            char[y:y + h] = np.roll(char[y:y + h], dx, 1)
            cs[y:y + h] = np.roll(cs[y:y + h], dx, 1)
        if bursting:
            dense = idx(DENSE)
            for _ in range(int(rng.poisson(1 + 3 * g))):       # битые блоки
                bw, bh = int(rng.integers(3, 17)), int(rng.integers(1, 4))
                bx, by = int(rng.integers(0, GW - bw)), int(rng.integers(0, GH - bh))
                cs[by:by + bh, bx:bx + bw] = CS(int(rng.choice((RED, CYAN, PINK, WHITE))), 0)
                char[by:by + bh, bx:bx + bw] = dense[rng.integers(0, len(dense), (bh, bw))]
            if rng.random() < 0.25:                            # кадр «прыгает»
                dy = int(rng.integers(-3, 4))
                char[:] = np.roll(char, dy, 0)
                cs[:] = np.roll(cs, dy, 0)

    # ── символы → пиксели ──
    def _build_atlas(self):
        pal = np.array(PAL_BASE, np.float32)
        for k, v in THEMES[self.p["theme"]][1].items():
            pal[k] = v
        self.palsh = (pal[:, None, :] * SHADES[None, :, None]).reshape(-1, 3)
        m = self.glyphs.masks
        self.atlas = (self.palsh[:, None, None, None, :] * m[None, :, :, :, None]).astype(np.uint8)
        d = self.glyphs.dens
        self.blockdens = np.where(d > 0, 0.30 + 0.70 * d, 0.0).astype(np.float32)
        self._atlas_theme = self.p["theme"]

    def raster(self, char, cs):
        if self._atlas_theme != self.p["theme"]:
            self._build_atlas()
        if self.p["mode"] == 0:
            a = self.atlas[cs.T, char.T]                       # (GW, GH, CW, CH, 3)
            return np.ascontiguousarray(a.transpose(0, 2, 1, 3, 4)).reshape(IW, IH, 3)
        rgb = (self.palsh[cs.T] * self.blockdens[char.T][..., None]).astype(np.uint8)
        return np.repeat(np.repeat(rgb, CW, 0), CH, 1)

    def _build_grain(self):
        amp = self.p["noise"] * 34.0
        w, h = IW // 2 + 48, IH // 2 + 48
        self._grain = []
        for _ in range(3):
            n = self.rng.normal(0.0, amp, (w, h))
            pair = []
            for a in (np.clip(n, 0, 255), np.clip(-n, 0, 255)):
                s = pygame.Surface((w, h), 0, 32)
                pygame.surfarray.blit_array(s, np.repeat(a.astype(np.uint8)[..., None], 3, 2))
                pair.append(pygame.transform.scale(s, (w * 2, h * 2)))
            self._grain.append(pair)
        self._grain_level = self.p["noise"]

    def _build_overlay(self):
        p = self.p
        self._ov_key = (p["scanlines"], p["vignette"])
        if not any(self._ov_key):
            self._overlay = None
            return
        x = np.arange(IW, dtype=np.float32)[:, None]
        y = np.arange(IH, dtype=np.float32)[None, :]
        m = np.ones((IW, IH), np.float32)
        if p["scanlines"]:
            m = m * (1.0 - 0.24 * (0.5 + 0.5 * np.cos(2.0 * np.pi * y / 3.0)))
        if p["vignette"]:
            r = np.hypot((x - IW / 2) / (IW / 2), (y - IH / 2) / (IH / 2))
            m = m * (1.0 - 0.46 * smoothstep(0.65, 1.40, r))
        self._overlay = pygame.Surface((IW, IH), 0, 32)
        pygame.surfarray.blit_array(self._overlay, np.repeat((m * 255).astype(np.uint8)[..., None], 3, 2))

    def post(self, arr):
        p, rng = self.p, self.rng
        sh = int(round(p["ca"] * 3.6))                         # красный канал уезжает вправо
        if self.burst > 0:
            sh += int(rng.integers(3, 10) * (0.5 + 0.6 * p["glitch"]))
        sh = min(sh, 28)
        if sh > 0:
            arr[sh:, :, 0] = arr[:-sh, :, 0]
            arr[:sh, :, 0] = 0
        pygame.surfarray.blit_array(self.canvas, arr)
        if p["bloom"]:
            small = pygame.transform.smoothscale(self.canvas, (IW // 6, IH // 6))
            small.fill((140, 140, 140), special_flags=pygame.BLEND_RGB_MULT)
            pygame.transform.smoothscale(small, (IW, IH), self._bloom)
            self.canvas.blit(self._bloom, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        if p["noise"] > 0.01:
            if self._grain_level != p["noise"]:
                self._build_grain()
            add, sub = self._grain[int(rng.integers(0, 3))]
            self.canvas.blit(add, (-int(rng.integers(0, 96)), -int(rng.integers(0, 96))),
                             special_flags=pygame.BLEND_RGB_ADD)
            self.canvas.blit(sub, (-int(rng.integers(0, 96)), -int(rng.integers(0, 96))),
                             special_flags=pygame.BLEND_RGB_SUB)
        if self._ov_key != (p["scanlines"], p["vignette"]):
            self._build_overlay()
        if p["scanlines"]:                                     # бегущая полоса, как на ЭЛТ
            self.canvas.blit(self._hum, (0, int((self.t * 38.0) % (IH + 240)) - 120),
                             special_flags=pygame.BLEND_RGB_ADD)
        if self._overlay is not None:
            self.canvas.blit(self._overlay, (0, 0), special_flags=pygame.BLEND_RGB_MULT)

    def render(self, dt=1 / 60):
        char, cs = self.compose()
        self.glitch(char, cs, dt)
        self.post(self.raster(char, cs))
        return self.canvas

    # ── окно ──
    def present(self, win):
        ww, wh = win.get_size()
        s = min(ww / IW, wh / IH)
        dw, dh = max(1, int(IW * s)), max(1, int(IH * s))
        ox, oy = (ww - dw) // 2, (wh - dh) // 2
        self.view = (ox, oy, dw, dh)
        if (dw, dh) != (ww, wh):
            win.fill((0, 0, 0))
        if (dw, dh) == (IW, IH):
            win.blit(self.canvas, (ox, oy))
        elif s < 1.0:
            win.blit(pygame.transform.smoothscale(self.canvas, (dw, dh)), (ox, oy))
        else:
            win.blit(pygame.transform.scale(self.canvas, (dw, dh)), (ox, oy))

    def look_at(self, pos):
        ox, oy, dw, dh = self.view
        cx = ox + dw * (0.5 + EYE_CX * UNIT / IW)
        cy = oy + dh * (0.5 + EYE_CY * UNIT / IH)
        self.mouse_target = np.array([
            np.clip((pos[0] - cx) / (0.42 * dw), -1.0, 1.0),
            np.clip((pos[1] - cy) / (0.42 * dh), -1.0, 1.0),
        ])
        self.idle = 0.0

    def draw_hud(self, win, font, small, fps):
        p = self.p
        ww, wh = win.get_size()
        if self.toast[1] > self.t:
            s = small.render(self.toast[0], True, (238, 234, 232))
            win.blit(s, (ww - s.get_width() - 14, 14))
        if not self.show_hud:
            return
        tracking = not (p["auto"] and self.idle > 3.5)
        rows = [
            ("MODE", MODE_NAMES[p["mode"]], None, "1 2 TAB"),
            ("THEME", THEMES[p["theme"]][0], None, "P"),
            ("GRAIN", f"{p['noise']:.2f}", p["noise"], "W S"),
            ("RED", f"{p['red']:.2f}", p["red"] / 1.5, "E D"),
            ("GLITCH", f"{p['glitch']:.2f}", p["glitch"] / 1.5, "R F"),
            ("CHANNELS", f"{p['ca']:.2f}", p["ca"] / 1.5, "T G"),
            ("PUPIL", f"{p['dilation']:.2f}", p["dilation"] - 0.6, "U J wheel"),
            ("PETALS", f"{p['petals']}", p["petals"] / 240, "I K"),
            ("FX", f"scan {int(p['scanlines'])} vig {int(p['vignette'])} glow {int(p['bloom'])}", None, "L V B"),
            ("GAZE", "mouse" if tracking else "autopilot", None, "A"),
        ]
        foot = ["SPACE blink · LMB flash · RMB/ENTER glitch",
                "N scene · X chaos · C reset · H hud",
                "F2 shot · F11 fullscreen · ESC exit"]
        pw, ph = 322, 14 + len(rows) * 17 + 8 + len(foot) * 15 + 8
        panel = pygame.Surface((pw, ph), pygame.SRCALPHA)
        panel.fill((12, 8, 11, 205))
        pygame.draw.rect(panel, (200, 40, 44, 255), (0, 0, pw, ph), 1)
        y = 8
        for name, val, frac, keys in rows:
            panel.blit(small.render(name, True, (214, 60, 60)), (10, y))
            if frac is None:
                panel.blit(small.render(val, True, (226, 220, 222)), (86, y))
            else:
                pygame.draw.rect(panel, (70, 30, 36), (86, y + 5, 90, 5))
                pygame.draw.rect(panel, (232, 60, 64), (86, y + 5, int(90 * min(1.0, max(0.0, frac))), 5))
                panel.blit(small.render(val, True, (226, 220, 222)), (184, y))
            k = small.render(keys, True, (140, 130, 136))
            panel.blit(k, (pw - k.get_width() - 10, y))
            y += 17
        y += 6
        for line in foot:
            panel.blit(small.render(line, True, (140, 130, 136)), (10, y))
            y += 15
        win.blit(panel, (12, wh - ph - 12))
        title = font.render("GLOOM EYE // TEXT FIELD", True, (228, 48, 48))
        win.blit(title, (14, 12))
        info = f"{fps:4.1f} fps · gaze {self.gaze[0]:+.2f},{self.gaze[1]:+.2f}"
        if self.blink_t >= 0:
            info += " · BLINK"
        if self.burst > 0:
            info += " · GLITCH"
        win.blit(small.render(info, True, (160, 150, 156)), (14, 14 + title.get_height()))


# клавиша (скан-код, не зависит от раскладки) → (параметр, направление)
ADJUST = {
    pygame.KSCAN_W: ("noise", 1), pygame.KSCAN_S: ("noise", -1),
    pygame.KSCAN_E: ("red", 1), pygame.KSCAN_D: ("red", -1),
    pygame.KSCAN_R: ("glitch", 1), pygame.KSCAN_F: ("glitch", -1),
    pygame.KSCAN_T: ("ca", 1), pygame.KSCAN_G: ("ca", -1),
    pygame.KSCAN_U: ("dilation", 1), pygame.KSCAN_J: ("dilation", -1),
    pygame.KSCAN_I: ("petals", 1), pygame.KSCAN_K: ("petals", -1),
}
TOGGLES = {
    pygame.KSCAN_L: ("scanlines", "scanlines"), pygame.KSCAN_V: ("vignette", "vignette"),
    pygame.KSCAN_B: ("bloom", "glow"), pygame.KSCAN_A: ("auto", "autopilot"),
}


def run(args):
    pygame.init()
    info = pygame.display.Info()
    scale = 1.0
    if args.width:
        scale = args.width / IW
    elif info.current_w > 0 and (IW > info.current_w * 0.96 or IH > info.current_h * 0.88):
        scale = min(info.current_w * 0.96 / IW, info.current_h * 0.88 / IH)
    win_size = (int(IW * scale), int(IH * scale))
    fullscreen = args.fullscreen

    def set_mode():
        if fullscreen:
            return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        return pygame.display.set_mode(win_size, pygame.RESIZABLE)

    win = set_mode()
    pygame.display.set_caption("gloom eye // text field")
    clock = pygame.time.Clock()
    mono = pygame.font.match_font(MONO_FONTS)
    font = pygame.font.Font(mono, 20)
    small = pygame.font.Font(mono, 13)

    app = App(args.seed, args.theme, args.mode)
    app.show_hud = not args.no_hud
    held = {}                    # зажатые клавиши параметров: скан-код → секунд
    running = True
    while running:
        dt = min(clock.tick(args.fps) / 1000.0, 0.1)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.VIDEORESIZE and not fullscreen:
                win_size = (max(480, e.w), max(280, e.h))
                win = set_mode()
            elif e.type == pygame.MOUSEMOTION:
                app.look_at(e.pos)
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    app.flash_light()
                elif e.button == 3:
                    app.glitch_burst()
            elif e.type == pygame.MOUSEWHEEL:
                app.adjust("dilation", e.y)
            elif e.type == pygame.KEYUP:
                held.pop(e.scancode, None)
            elif e.type == pygame.KEYDOWN:
                k = e.scancode
                if k == pygame.KSCAN_ESCAPE:
                    running = False
                elif k in ADJUST:
                    app.adjust(ADJUST[k][0], ADJUST[k][1])
                    held[k] = 0.0
                elif k in TOGGLES:
                    key, label = TOGGLES[k]
                    app.p[key] = not app.p[key]
                    app.say(f"{label} {'on' if app.p[key] else 'off'}")
                elif k == pygame.KSCAN_SPACE:
                    app.blink()
                elif k in (pygame.KSCAN_RETURN, pygame.KSCAN_KP_ENTER):
                    app.glitch_burst()
                elif k in (pygame.KSCAN_1, pygame.KSCAN_2):
                    app.p["mode"] = 0 if k == pygame.KSCAN_1 else 1
                elif k == pygame.KSCAN_TAB:
                    app.p["mode"] = (app.p["mode"] + 1) % 2
                elif k == pygame.KSCAN_P:
                    app.p["theme"] = (app.p["theme"] + 1) % len(THEMES)
                    app.say(f"theme {THEMES[app.p['theme']][0]}")
                elif k == pygame.KSCAN_N:
                    app.new_scene()
                elif k == pygame.KSCAN_X:
                    app.chaos()
                elif k == pygame.KSCAN_C:
                    app.reset()
                elif k == pygame.KSCAN_H:
                    app.show_hud = not app.show_hud
                elif k == pygame.KSCAN_F2:
                    app.screenshot()
                elif k == pygame.KSCAN_F11:
                    fullscreen = not fullscreen
                    win = set_mode()

        for k in list(held):         # удержание клавиши = плавная прокрутка значения
            held[k] += dt
            if held[k] > 0.35:
                app.adjust(ADJUST[k][0], ADJUST[k][1])
                held[k] -= 0.07

        app.update(dt)
        app.render(dt)
        app.present(win)
        app.draw_hud(win, font, small, clock.get_fps())
        pygame.display.flip()
    pygame.quit()


def shot(args):
    """Отрисовать кадр в PNG без окна."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    pygame.init()
    app = App(args.seed, args.theme, args.mode)
    app.next_blink = 99.0
    for _ in range(75):
        app.update(1 / 30)
    app.render(1 / 30)
    pygame.image.save(app.canvas, args.shot)
    print(f"saved {args.shot} ({IW}x{IH})")
    pygame.quit()


def main():
    ap = argparse.ArgumentParser(description="gloom eye — интерактивный текстовый глаз")
    ap.add_argument("--width", type=int, default=0, help="ширина окна, по умолчанию 1:1 (1350)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--theme", type=int, default=0, help="0 BLOOD, 1 SAKURA, 2 VOID, 3 AMBER")
    ap.add_argument("--mode", type=int, default=0, help="0 ASCII, 1 PIXEL")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--shot", metavar="PNG", help="сохранить один кадр в файл и выйти")
    args = ap.parse_args()
    if args.shot:
        shot(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
