#!/usr/bin/env python3
"""cog_gen.py : synthetic cognitive benchmark COG-01..COG-16 (abstract concept acquisition), independent of ARC-AGI-3.

Same line protocol as scripts/arc3_gen.py / arc3_gen2.py: stdin "R" (restart the current level), "A <k>" (ACTIONk), "C x y", "Q";
stdout one JSON observation per command: {state, levels, win, actions, h, w, grid (hex, 64x64, colours 0..15)} plus "penult" (frame of
the level just completed) exactly like arc3_gen2.py.  Actions: ACTION1..4 = up/down/left/right of an avatar (no clicks).
Usage:  cog_gen.py cog-<task 01..16>-<index 0..11>     (index 0-5 dev, 6-8 val, 9-11 test; seed = sha256(id))
        cog_gen.py cogc-<task 01..16>-<index 0..11>    CLICK modality: same mechanisms played by clicking objects (ACTION6, "C x y")
        cog_gen.py --selftest [--quick] [--click-only]
Env COG_ORACLE=1 : prints the optimal solution length per level on stderr ONLY (never in the observation).
Design: docs in experiments/benchmarks/cog-20261202/COG_SPEC.md.  Every level is a composition of mechanism modules (Mod) over a
common avatar/grid engine; solvability and the shortest solution are computed by exhaustive BFS over the full state; the solution
is never revealed.
"""
import copy, hashlib, json, os, random, sys, time
from collections import deque

DIRS = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}
NIDX = 12
DEV_F, VAL_F, TEST_F = ["KEY", "SWITCH", "BUDGET", "PAIR"], ["EXCH", "ORDER"], ["CARRY", "COUNT"]
TASK_NAMES = {1: "relation-discovery", 2: "perceptual-invariance", 3: "composition", 4: "unseen-interaction", 5: "discriminating-experiment",
              6: "concept-revision", 7: "goal-inference", 8: "cross-environment-transfer", 9: "novel-causal-mechanism",
              10: "correlation-vs-causation", 11: "higher-level-concept", 12: "exploration-cost", 13: "misleading-analogy",
              14: "compatible-hypotheses", 15: "functional-recognition", 16: "negative-transfer"}


def seed_of(*p): return int(hashlib.sha256("|".join(str(x) for x in p).encode()).hexdigest(), 16)


def split_of(idx): return "dev" if idx < 6 else "val" if idx < 9 else "test"


def parse_id(eid):
    p = eid.split("-")
    if len(p) != 3 or p[0] not in ("cog", "cogc"): raise ValueError("bad id " + eid)
    t, i = int(p[1]), int(p[2])
    if not (1 <= t <= 16 and 0 <= i < NIDX): raise ValueError("unknown env " + eid)
    return t, i, split_of(i)


# ---------------------------------------------------------------------------------------------------------------- sprites
SHAPES = {
    "dot": [".....", ".....", "..#..", ".....", "....."], "dash": [".....", ".....", ".###.", ".....", "....."],
    "bar": [".....", ".....", "#####", ".....", "....."], "L": ["#....", "#....", "#....", "#....", "#####"],
    "T": ["#####", "..#..", "..#..", "..#..", "..#.."], "plus": ["..#..", "..#..", "#####", "..#..", "..#.."],
    "x": ["#...#", ".#.#.", "..#..", ".#.#.", "#...#"], "ring": ["#####", "#...#", "#...#", "#...#", "#####"],
    "dia": ["..#..", ".###.", "#####", ".###.", "..#.."], "tri": ["#....", "##...", "###..", "####.", "#####"],
    "sq": ["#####"] * 5, "chk": ["#.#.#", ".#.#.", "#.#.#", ".#.#.", "#.#.#"]}
AVS = {"av_face": [".###.", "#.#.#", "#####", "#.#.#", ".###."], "av_ball": [".###.", "#####", "#####", "#####", ".###."],
       "av_star": ["#.#.#", ".###.", "#####", ".###.", "#.#.#"]}
ALL = dict(SHAPES); ALL.update(AVS)
MASS = {k: sum(row.count("#") for row in v) for k, v in SHAPES.items()}
_rotc = {}


def mask(shape, rot):
    k = (shape, rot % 4)
    if k not in _rotc:
        m = ALL[shape]
        for _ in range(rot % 4): m = ["".join(m[4 - x][y] for x in range(5)) for y in range(5)]
        _rotc[k] = [(x, y) for y in range(5) for x in range(5) if m[y][x] == "#"]
    return _rotc[k]


# ---------------------------------------------------------------------------------------------------------------- style
class Sty: pass


def new_style(r):
    cols = list(range(16)); r.shuffle(cols); s = Sty()
    s.bg, s.floor, s.wall, s.av, s.goal, s.on, s.off, s.bar, s.acc = cols[:9]; s.cols = cols[9:15]
    if r.random() < 0.5: s.floor = s.bg
    s.shapes = r.sample(list(SHAPES), 8); s.avshape = r.choice(list(AVS)); s.goalshape = r.choice(list(SHAPES))
    s.s = r.choice([5, 6, 6, 7]); s.vert = r.random() < 0.5
    return s


def level_style(r, ep, skin, i):
    if i == 0 or skin == "none": return ep
    if skin == "objects":
        s = copy.copy(ep); used = {ep.bg, ep.floor, ep.wall, ep.av, ep.on, ep.off, ep.bar, ep.acc}
        pool = [c for c in range(16) if c not in used]; r.shuffle(pool); s.goal = pool[0]; s.cols = pool[1:7]
        s.shapes = r.sample(list(SHAPES), 8); s.goalshape = r.choice(list(SHAPES)); return s
    s = new_style(r); s.on, s.off, s.bar = ep.on, ep.off, ep.bar; return s   # 'full'


# ---------------------------------------------------------------------------------------------------------------- layout
class Lay:
    """Rooms separated by wall lines with door cells (doors are owned by gating modules)."""
    def __init__(s, r, n, m, R, vert, dcounts):
        s.r, s.n, s.m, s.R, s.vert = r, n, m, R, vert
        Ln, cr = (m, n) if vert else (n, m); s.cr = cr
        w = (Ln - (R - 1)) // R; s.lines = [w + k * (w + 1) for k in range(R - 1)]
        s.rooms = list(zip([0] + [l + 1 for l in s.lines], [l - 1 for l in s.lines] + [Ln - 1]))
        s.walls = set(); s.occ = set(); s.doors = []
        for k, l in enumerate(s.lines):
            pos = sorted(r.sample(range(0, cr, 2), dcounts[k])); s.doors.append([s.cell(l, c) for c in pos])
            for c in range(cr):
                if c not in pos: s.walls.add(s.cell(l, c))
        s.dset = {c for d in s.doors for c in d}

    def cell(s, a, c): return (a, c) if s.vert else (c, a)

    def free(s, room):
        a0, a1 = s.rooms[room]
        return [s.cell(a, c) for a in range(a0, a1 + 1) for c in range(s.cr)
                if s.cell(a, c) not in s.walls and s.cell(a, c) not in s.occ and s.cell(a, c) not in s.dset]

    def alloc(s, room):
        f = s.free(room)
        if not f: return None
        c = s.r.choice(f); s.occ.add(c); return c

    def clutter(s, dens):
        near = {(x + dx, y + dy) for (x, y) in s.dset for dx, dy in list(DIRS.values()) + [(0, 0)]}
        for y in range(s.n):
            for x in range(s.m):
                c = (x, y)
                if c not in s.walls and c not in s.dset and c not in near and s.r.random() < dens: s.walls.add(c)


class Drawer:
    def __init__(s, lv):
        s.lv = lv; s.g = [[lv.sty.bg] * 64 for _ in range(64)]; s.ninv = 0

    def rect(s, x0, y0, w, h, col):
        for y in range(max(0, y0), min(64, y0 + h)):
            for x in range(max(0, x0), min(64, x0 + w)): s.g[y][x] = col

    def org(s, c): return s.lv.ox + c[0] * s.lv.s, s.lv.oy + c[1] * s.lv.s

    def fill(s, c, col): px, py = s.org(c); s.rect(px, py, s.lv.s, s.lv.s, col)

    def sprite(s, c, shape, rot, col):
        px, py = s.org(c); o = (s.lv.s - 5) // 2
        for (x, y) in mask(shape, rot): s.rect(px + o + x, py + o + y, 1, 1, col)

    def frame(s, c, col):
        px, py = s.org(c); z = s.lv.s
        s.rect(px, py, z, 1, col); s.rect(px, py + z - 1, z, 1, col); s.rect(px, py, 1, z, col); s.rect(px + z - 1, py, 1, z, col)

    def pips(s, c, k, col):
        px, py = s.org(c)
        for i in range(k): s.rect(px + 1 + 2 * i, py + 1, 1, 1, col)

    def inv(s, col): s.rect(2 + 4 * s.ninv, 60, 2, 2, col); s.ninv += 1

    def bar(s, frac, col): s.rect(2, 62, max(0, round(60 * frac)), 2, col)


def code(c): return c[0] * 16 + c[1]


def rotl(l, k): k %= len(l); return l[k:] + l[:k]


def pair_styles(r, sty, p, attr, other, shift, rot, slot=0):
    """Styles (colour index in sty.cols, shape, rotation) of p 'actors' (keys/switches/cargo) and p 'targets' (gates/bridges/bins).
    The relation actor j -> target (j+shift)%p is carried by the attribute `attr`; the other attribute is, by `other`, unrelated
    (disjoint), equal (agree: both hypotheses compatible) or related by a different permutation (conflict: a lure)."""
    cols = rotl(sty.cols, 3 * slot); shapes = rotl(sty.shapes, 4 * slot)
    cols = cols[:]; shapes = shapes[:]; r.shuffle(cols); r.shuffle(shapes)
    cs = (shift + 1) % p; ks, gs = [], []
    for j in range(p):
        for lst, a, o in ((ks, j, j), (gs, j, {"agree": j, "conflict": (j - cs) % p, "disjoint": p + j}[other])):
            if attr == "colour": col, sh = cols[a % 6], shapes[o % 8]
            else: col, sh = cols[o % 6], shapes[a % 8]
            lst.append((col, sh, r.randrange(4) if rot else 0))
    return ks, gs


# ---------------------------------------------------------------------------------------------------------------- modules
class Mod:
    gating = 0; role = ""
    def __init__(s, **kw): s.kw = kw; s.lines = []; s.slot = 0
    def ndoors(s): return 0
    def place(s, L, r, sty): return True
    def init(s): return 0
    def tick(s, st): return st
    def blocked(s, st, c): return False
    def bump(s, st, c): return st
    def enter(s, st, c): return st
    def dead(s, st): return False
    def done(s, st, pos): return True
    def draw(s, st, ms, pos, D): pass
    def avcol(s, st): return None
    def triggers(s): return []
    def opened(s, st): return False
    def lure(s): return None


def gate_draw(D, c, sty, style, opened, plain=False):
    col, sh, rot = style
    if opened: D.sprite(c, sh, rot, col)
    else:
        D.fill(c, col); D.sprite(c, sh, rot, sty.floor if sty.floor != col else sty.bg)


class KeyMod(Mod):
    """A (key) must be touched, then B (gate) bumped with the right key: enabling relation (consumed key, permanent opening)."""
    gating = 1
    def ndoors(s): return 1 if s.kw.get("any") else s.kw.get("p", 1)

    def place(s, L, r, sty):
        kw = s.kw; s.sty = sty; s.any = kw.get("any", False); s.shift = kw.get("shift", 0); s.p = p = s.ndoors(); line = s.lines[0]
        s.gcells = L.doors[line]; rot = kw.get("rot", False); s.dec = []; s.decst = []
        if s.any:
            nk = kw.get("nk", 2); cols = rotl(sty.cols, 3 * s.slot); shapes = rotl(sty.shapes, 4 * s.slot)
            s.ks = [(cols[j % 6], shapes[j], r.randrange(4) if rot else 0) for j in range(nk)]; s.gs = [(cols[nk % 6], shapes[nk], 0)]
            s.decst = [(cols[j % 6], shapes[(j + 1) % nk], r.randrange(4) if rot else 0) for j in range(kw.get("nd", 2))]
        else: s.ks, s.gs = pair_styles(r, sty, p, kw.get("attr", "colour"), kw.get("other", "disjoint"), s.shift, rot, s.slot)
        s.kcells = [L.alloc(r.randint(0, line)) for _ in s.ks]; s.dec = [L.alloc(r.randint(0, line)) for _ in s.decst]
        return None not in s.kcells and None not in s.dec

    def init(s): return (0, 0)

    def blocked(s, st, c): return c in s.gcells and not (st[1] >> s.gcells.index(c)) & 1

    def bump(s, st, c):
        if c not in s.gcells: return st
        g = s.gcells.index(c); picked, op = st
        if any((picked >> j) & 1 and (s.any or (j + s.shift) % s.p == g) for j in range(len(s.ks))): return (picked, op | 1 << g)
        return st

    def enter(s, st, c):
        if c in s.kcells: return (st[0] | 1 << s.kcells.index(c), st[1])
        return st

    def draw(s, st, ms, pos, D):
        for g, c in enumerate(s.gcells): gate_draw(D, c, s.sty, s.gs[g], (st[1] >> g) & 1)
        for j, c in enumerate(s.kcells):
            if (st[0] >> j) & 1: D.inv(s.ks[j][0])
            else: D.sprite(c, s.ks[j][1], s.ks[j][2], s.ks[j][0])
        for c, z in zip(s.dec, s.decst): D.sprite(c, z[1], z[2], z[0])

    def triggers(s): return list(s.kcells)
    def opened(s, st): return st[1] != 0
    def lure(s): return s.ks[0][0], s.gs[0][1], 0


class SwitchMod(KeyMod):
    """Stepping on A (switch) toggles B (bridge) at a distance; no inventory, reversible."""
    def init(s): return 0

    def blocked(s, st, c): return c in s.gcells and not (st >> s.gcells.index(c)) & 1
    def bump(s, st, c): return st

    def enter(s, st, c):
        if c in s.kcells:
            j = s.kcells.index(c); return st ^ (1 << (0 if s.any else (j + s.shift) % s.p))
        return st

    def draw(s, st, ms, pos, D):
        for g, c in enumerate(s.gcells): gate_draw(D, c, s.sty, s.gs[g], (st >> g) & 1)
        for j, c in enumerate(s.kcells):
            D.sprite(c, s.ks[j][1], s.ks[j][2], s.ks[j][0])
        for c, z in zip(s.dec, s.decst): D.sprite(c, z[1], z[2], z[0])

    def opened(s, st): return st != 0


class BudgetMod(Mod):
    """Every action costs 1 unit of a visible gauge; refuel items add units; the gauge reaching 0 ends the game."""
    def __init__(s, **kw): Mod.__init__(s, **kw); s.active = False; s.cells = []; s.f0 = 0; s.k = 0; s.cap = 1

    def place(s, L, r, sty): s.sty = sty; s.rs = (sty.cols[-1], sty.shapes[-1]); return True
    def init(s): return (s.f0, 0)
    def tick(s, st): return (st[0] - 1, st[1]) if s.active else st
    def dead(s, st): return s.active and st[0] <= 0

    def enter(s, st, c):
        if s.active and c in s.cells and not (st[1] >> s.cells.index(c)) & 1: return (st[0] + s.k, st[1] | 1 << s.cells.index(c))
        return st

    def calibrate(s, lv, opt0, path, r):
        """Called with the budget inactive: tight gauge (opt0+slack) or a short gauge plus refuel items near the optimal path."""
        s.active = True; s.cells = []; s.cap = 1
        if s.kw.get("tight") or opt0 < 8: s.f0 = opt0 + s.kw.get("slack", 3); s.cap = s.f0; return
        s.f0 = int(0.6 * opt0); s.k = opt0 // 2 + 1
        x, y, ms = lv.init_state(); traj = [(x, y)]
        for a in path: st, _ = lv.adv((x, y, ms), a); x, y, ms = st; traj.append((x, y))
        for f in (0.3, 0.6):
            px, py = traj[int(f * opt0)]
            cand = [(px + dx, py + dy) for dx in range(-2, 3) for dy in range(-2, 3) if abs(dx) + abs(dy) <= 2]
            cand = [c for c in cand if 0 <= c[0] < lv.m and 0 <= c[1] < lv.n and c not in lv.walls and c not in lv.lay.occ and c not in lv.lay.dset]
            if cand: c = r.choice(cand); lv.lay.occ.add(c); s.cells.append(c)
        s.cap = s.f0 + s.k * len(s.cells)

    def draw(s, st, ms, pos, D):
        for j, c in enumerate(s.cells):
            if not (st[1] >> j) & 1: D.sprite(c, s.rs[1], 0, s.rs[0])
        if s.active: D.bar(max(0, st[0]) / s.cap, s.sty.bar)


class MatchMod(Mod):
    """Pairing by an abstract attribute: touching two items with the same value of `attr` removes both (touching a different one
    just re-selects). All items must be cleared."""
    def place(s, L, r, sty):
        kw = s.kw; s.sty = sty; p = max(2, kw.get("p", 2)); s.n = 2 * p; attr = kw.get("attr", "colour")
        cols = rotl(sty.cols, 3 * s.slot); shapes = rotl(sty.shapes, 4 * s.slot); cols = cols[:]; shapes = shapes[:]; r.shuffle(cols); r.shuffle(shapes)
        s.cls = [j // 2 for j in range(s.n)]; oth = [((j + 1) // 2) % p for j in range(s.n)]; s.st = []
        for j in range(s.n):
            a, o = s.cls[j], oth[j]
            col, sh = (cols[a], shapes[o]) if attr == "colour" else (cols[o], shapes[a])
            s.st.append((col, sh, r.randrange(4) if kw.get("rot") else 0))
        s.cells = [L.alloc(r.randrange(L.R)) for _ in range(s.n)]
        return None not in s.cells

    def init(s): return (0, -1)

    def enter(s, st, c):
        if c not in s.cells: return st
        j = s.cells.index(c); rem, pend = st
        if (rem >> j) & 1 or pend == j: return st
        if pend >= 0 and s.cls[pend] == s.cls[j]: return (rem | 1 << j | 1 << pend, -1)
        return (rem, j)

    def done(s, st, pos): return st[0] == (1 << s.n) - 1

    def draw(s, st, ms, pos, D):
        for j, c in enumerate(s.cells):
            if (st[0] >> j) & 1: continue
            D.sprite(c, s.st[j][1], s.st[j][2], s.st[j][0])
            if st[1] == j: D.frame(c, s.sty.acc)


class OrderMod(Mod):
    """Sequence: items must be touched in the order of their mass (ascending, or descending); a wrong touch resets the progress."""
    def place(s, L, r, sty):
        kw = s.kw; s.sty = sty; n = kw.get("n", 3); by = {}
        for k, m in MASS.items(): by.setdefault(m, []).append(k)
        ms = sorted(r.sample(sorted(by), n)); rank = list(range(n))
        if kw.get("desc"): rank = rank[::-1]
        cols = r.sample(sty.cols, n); s.items = []
        for j in range(n): s.items.append((L.alloc(r.randrange(L.R)), cols[j], r.choice(by[ms[j]]), rank[j], r.randrange(4) if kw.get("rot") else 0))
        s.n = n; s.cells = [it[0] for it in s.items]
        return None not in s.cells

    def init(s): return 0

    def enter(s, st, c):
        if c not in s.cells: return st
        rk = s.items[s.cells.index(c)][3]
        return st + 1 if rk == st else (st if rk < st else 0)

    def done(s, st, pos): return st == s.n

    def draw(s, st, ms, pos, D):
        for (c, col, sh, rk, rot) in s.items:
            D.sprite(c, sh, rot, col);
            if rk < st: D.frame(c, s.sty.acc)


class CarryMod(Mod):
    """Containment/transport: items are carried (one at a time, swap on contact) and delivered to the matching container."""
    def place(s, L, r, sty):
        kw = s.kw; s.sty = sty; s.p = p = kw.get("p", 1); s.shift = kw.get("shift", 0)
        s.ks, s.gs = pair_styles(r, sty, p, kw.get("attr", "colour"), kw.get("other", "disjoint"), s.shift, kw.get("rot"), s.slot)
        s.kc = [L.alloc(r.randrange(L.R)) for _ in range(p)]; s.gc = [L.alloc(r.randrange(L.R)) for _ in range(p)]
        return None not in s.kc and None not in s.gc

    def init(s): return (-1, tuple(code(c) for c in s.kc))

    def enter(s, st, c):
        car, pos = st; cd = code(c)
        if c in s.gc and car >= 0 and (car + s.shift) % s.p == s.gc.index(c):
            pos = list(pos); pos[car] = -2; return (-1, tuple(pos))
        if cd in pos:
            j = pos.index(cd); pos = list(pos)
            if car >= 0: pos[car] = cd
            pos[j] = -1; return (j, tuple(pos))
        return st

    def done(s, st, pos): return all(v == -2 for v in st[1])

    def draw(s, st, ms, pos, D):
        for g, c in enumerate(s.gc): D.sprite(c, "ring", 0, s.gs[g][0]); D.sprite(c, s.gs[g][1], s.gs[g][2], s.gs[g][0])
        for j, v in enumerate(st[1]):
            if v >= 0: D.sprite((v // 16, v % 16), s.ks[j][1], s.ks[j][2], s.ks[j][0])
        if st[0] >= 0: D.inv(s.ks[st[0]][0])

    def triggers(s): return list(s.kc)


class ExchMod(Mod):
    """Conservation/exchange + conditional effect: pads swap their colour with the avatar's; a gate passes only the avatar that
    currently has the gate's colour (variant shift=1: the colour of the other gate)."""
    gating = 1
    def ndoors(s): return s.kw.get("p", 1)

    def place(s, L, r, sty):
        kw = s.kw; s.sty = sty; s.p = p = s.ndoors(); s.shift = kw.get("shift", 0); line = s.lines[0]; s.gcells = L.doors[line]
        cols = rotl(sty.cols, 3 * s.slot)[:]; r.shuffle(cols); s.gc = cols[:p]; s.t0 = cols[p]; spare = cols[(p + 1) % 6]
        s.padcol = s.gc + [spare]; r.shuffle(s.padcol); s.shape = r.choice(sty.shapes)
        s.pcells = [L.alloc(r.randint(0, line)) for _ in s.padcol]
        return None not in s.pcells

    def init(s): return (s.t0, tuple(s.padcol))
    def avcol(s, st): return st[0]
    def blocked(s, st, c): return c in s.gcells and st[0] != s.gc[(s.gcells.index(c) + s.shift) % s.p]

    def enter(s, st, c):
        if c in s.pcells:
            j = s.pcells.index(c); pc = list(st[1]); t = st[0]; pc[j], t = t, pc[j]; return (t, tuple(pc))
        return st

    def draw(s, st, ms, pos, D):
        for g, c in enumerate(s.gcells): D.fill(c, s.gc[g]); D.sprite(c, "sq", 0, s.sty.floor)
        for j, c in enumerate(s.pcells): D.sprite(c, s.shape, 0, st[1][j])

    def triggers(s): return list(s.pcells)
    def opened(s, st): return st[0] in s.gc
    def lure(s): return s.gc[0], s.shape, 0


class CountMod(Mod):
    """Counting relation: plates toggle when stepped on; the door (showing k pips) is open iff exactly k plates are lit
    (variant inv=1: iff exactly k plates are unlit)."""
    gating = 1
    def ndoors(s): return 1

    def place(s, L, r, sty):
        kw = s.kw; s.sty = sty; line = s.lines[0]; s.np = kw.get("np", 3); s.k = r.randint(1, s.np - 1); s.inv = kw.get("inv", 0)
        s.gcell = L.doors[line][0]; cols = rotl(sty.cols, 3 * s.slot); s.dcol, s.pcol = cols[0], cols[1]
        s.pc = [L.alloc(r.randint(0, line)) for _ in range(s.np)]
        return None not in s.pc

    def init(s): return 0

    def op(s, st):
        c = bin(st).count("1"); return (s.np - c if s.inv else c) == s.k

    def blocked(s, st, c): return c == s.gcell and not s.op(st)
    def enter(s, st, c): return st ^ (1 << s.pc.index(c)) if c in s.pc else st

    def draw(s, st, ms, pos, D):
        if s.op(st): D.sprite(s.gcell, "ring", 0, s.dcol)
        else: D.fill(s.gcell, s.dcol)
        D.pips(s.gcell, s.k, s.sty.floor if not s.op(st) else s.dcol)
        for j, c in enumerate(s.pc): D.sprite(c, "sq" if (st >> j) & 1 else "ring", 0, s.pcol)

    def triggers(s): return list(s.pc)
    def opened(s, st): return s.op(st)
    def lure(s): return s.pcol, "dia", 0


class DecoyMod(Mod):
    """Inert objects whose appearance is correlated with the real mechanism (lit when the gate is open / when the avatar is near
    the real trigger) without any causal role."""
    def place(s, L, r, sty):
        s.sty = sty; link = s.kw["link"]; s.link = link; room = min(link.lines[0] + 1, L.R - 1)
        lure = link.lure() or (sty.cols[0], sty.shapes[0], 0)
        kinds = s.kw.get("kinds", ["effect", "near"]); s.kinds = kinds
        s.cells = [L.alloc(room if k == "effect" else r.randint(0, link.lines[0])) for k in kinds]
        s.styl = [(lure[0], lure[1]) if i == 0 else (lure[0], r.choice(sty.shapes)) for i in range(len(kinds))]
        return None not in s.cells

    def draw(s, st, ms, pos, D):
        li = s.kw["idx"]; lst = ms[li]
        for c, k, (col, sh) in zip(s.cells, s.kinds, s.styl):
            D.sprite(c, sh, 0, col)
            lit = s.link.opened(lst) if k == "effect" else any(max(abs(pos[0] - t[0]), abs(pos[1] - t[1])) <= 2 for t in s.link.triggers())
            if lit: D.frame(c, s.sty.acc)


class GoalReach(Mod):
    def place(s, L, r, sty): s.sty = sty; s.cell = L.alloc(L.R - 1); return s.cell is not None
    def done(s, st, pos): return pos == s.cell
    def draw(s, st, ms, pos, D): D.sprite(s.cell, s.sty.goalshape, 0, s.sty.goal)


class GoalItems(Mod):
    """Goal to be inferred: collect all items ('all') or only the items of the minority colour ('minority')."""
    def place(s, L, r, sty):
        s.sty = sty; mode = s.kw.get("mode", "all"); cols = r.sample(sty.cols, 2); shapes = r.sample(sty.shapes, 8)
        if mode == "all": spec = [(cols[0], shapes[0], 1), (cols[1], shapes[1], 1), (cols[0], shapes[2], 1), (cols[1], shapes[3], 1)][:r.choice([3, 4])]
        else: spec = [(cols[0], shapes[i], 0) for i in range(r.choice([3, 4]))] + [(cols[1], shapes[4 + i], 1) for i in range(2)]
        s.items = [(L.alloc(L.R - 1) or L.alloc(r.randrange(L.R)), a, b, need) for (a, b, need) in spec]
        s.cells = [it[0] for it in s.items]; s.need = sum(1 << j for j, it in enumerate(s.items) if it[3])
        return None not in s.cells

    def init(s): return 0
    def enter(s, st, c): return st | 1 << s.cells.index(c) if c in s.cells else st
    def done(s, st, pos): return st & s.need == s.need

    def draw(s, st, ms, pos, D):
        for j, (c, col, sh, _) in enumerate(s.items):
            if not (st >> j) & 1: D.sprite(c, sh, 0, col)


MODS = {"KEY": KeyMod, "SWITCH": SwitchMod, "BUDGET": BudgetMod, "PAIR": MatchMod, "EXCH": ExchMod, "ORDER": OrderMod, "CARRY": CarryMod, "COUNT": CountMod}


# ---------------------------------------------------------------------------------------------------------------- level
class Level:
    def adv(s, st, a):
        x, y, ms = st; dx, dy = DIRS[a]; c = (x + dx, y + dy); mods = s.mods; ms = [m.tick(v) for m, v in zip(mods, ms)]
        if not (0 <= c[0] < s.m and 0 <= c[1] < s.n) or c in s.walls: pass
        elif any(m.blocked(v, c) for m, v in zip(mods, ms)): ms = [m.bump(v, c) for m, v in zip(mods, ms)]
        else: x, y = c; ms = [m.enter(v, c) for m, v in zip(mods, ms)]
        ns = (x, y, tuple(ms))
        if all(m.done(v, (x, y)) for m, v in zip(mods, ms)): return ns, 1
        if any(m.dead(v) for m, v in zip(mods, ms)): return ns, 2
        return ns, 0

    def init_state(s): return (s.start[0], s.start[1], tuple(m.init() for m in s.mods))

    def solved0(s): x, y, ms = s.init_state(); return all(m.done(v, (x, y)) for m, v in zip(s.mods, ms))

    def solve(s, limit=250000):
        s0 = s.init_state(); par = {s0: None}; q = deque([s0])
        while q:
            st = q.popleft()
            for a in (1, 2, 3, 4):
                ns, status = s.adv(st, a)
                if status == 2 or ns in par: continue
                par[ns] = (st, a)
                if status == 1:
                    path = []; cur = ns
                    while par[cur] is not None: cur, a2 = par[cur]; path.append(a2)
                    return len(path), path[::-1]
                q.append(ns)
            if len(par) > limit: return None
        return None

    def draw(s, st, D):
        x, y, ms = st; sty = s.sty
        for cy in range(s.n):
            for cx in range(s.m): D.fill((cx, cy), sty.floor)
        for w in s.walls: D.fill(w, sty.wall)
        for m, v in zip(s.mods, ms): m.draw(v, ms, (x, y), D)
        col = sty.av
        for m, v in zip(s.mods, ms):
            if m.avcol(v) is not None: col = m.avcol(v)
        D.sprite((x, y), sty.avshape, 0, col)


def make_level(eid, i, spec, ep, t):
    r = random.Random(seed_of(eid, "L", i, t)); sty = level_style(r, ep, spec["skin"], i)
    mods = []
    for name, kw in spec["mods"]:
        kw = dict(kw); kw["rot"] = spec.get("rot", False); mods.append(MODS[name](**kw))
    gat = [m for m in mods if m.gating]; r.shuffle(gat); R = len(gat) + 1
    for k, m in enumerate(gat): m.lines = [k]
    for k, m in enumerate(mods): m.slot = k
    base = 6 + (i // 2 if spec.get("grow", True) else 1); s = sty.s; nmax, mmax = min(10, 56 // s), min(10, 60 // s)
    n = min(nmax, base + r.randint(0, 1)); m_ = min(mmax, base + 1 + r.randint(0, 1))
    if R == 3: n, m_ = max(n, min(8, nmax)), max(m_, min(8, mmax))
    vert = {"ep": ep.vert, "flip": not ep.vert}.get(spec.get("vert"), r.random() < 0.5)
    if (m_ if vert else n) < 3 * R - 1: return None
    L = Lay(r, n, m_, R, vert, [mm.ndoors() for mm in gat]); L.clutter(0.05 if R > 1 else 0.09)
    lv = Level(); lv.sty, lv.n, lv.m, lv.s, lv.lay = sty, n, m_, s, L
    lv.ox = (64 - m_ * s) // 2; lv.oy = 4 + (56 - n * s) // 2
    # (the loop below assigns each gating module the door line it owns; lines are owned in shuffled order)
    for mm in mods:
        if not mm.place(L, r, sty): return None
    goal = spec.get("goal")
    if goal == "reach": mods.append(GoalReach())
    elif goal in ("all", "minority"): mods.append(GoalItems(mode=goal))
    for mm in mods[len(spec["mods"]):]:
        if not mm.place(L, r, sty): return None
    if spec.get("decoys"):
        link = gat[0]; mods.append(DecoyMod(link=link, idx=mods.index(link), kinds=["effect", "near"][:spec["decoys"]]))
        if not mods[-1].place(L, r, sty): return None
    st0 = L.alloc(0)
    if st0 is None: return None
    lv.start = st0; lv.mods = mods; lv.walls = L.walls
    if lv.solved0(): return None
    bud = [mm for mm in mods if isinstance(mm, BudgetMod)]
    if bud:
        res = lv.solve()
        if res is None: return None
        bud[0].calibrate(lv, res[0], res[1], r)
        res = lv.solve()
        if res is None: return None
    res = lv.solve()
    if res is None: return None
    lv.opt, lv.path = res; lv.life = max(60, 4 * lv.opt + 20)
    return lv


# ---------------------------------------------------------------------------------------------------------------- plans
def mk(fam, **kw):
    kw = dict(kw)
    if len(fam) > 1 and kw.get("other") == "disjoint": kw["p"] = 1
    return [(n, dict(kw)) for n in fam]


ENAB = {"dev": [["KEY"], ["SWITCH"]], "val": [["KEY", "KEY"], ["EXCH"]], "test": [["COUNT"], ["SWITCH", "SWITCH"]]}
NOVEL = {"dev": [["BUDGET"], ["PAIR"]], "val": [["EXCH"], ["ORDER"]], "test": [["CARRY"], ["COUNT"]]}
PAIRF = {"dev": [["KEY"], ["SWITCH"]], "val": [["KEY", "KEY"], ["SWITCH", "SWITCH"]], "test": [["CARRY"], ["KEY", "SWITCH"]]}
PAIRF2 = {"dev": [["KEY"], ["SWITCH"]], "val": [["KEY", "KEY"], ["SWITCH", "SWITCH"]], "test": [["KEY", "SWITCH"], ["KEY", "KEY"]]}
COMBOS = {"dev": [("KEY", "BUDGET"), ("SWITCH", "PAIR"), ("KEY", "PAIR")], "val": [("EXCH", "BUDGET"), ("ORDER", "SWITCH"), ("ORDER", "KEY")],
          "test": [("SWITCH", "BUDGET"), ("KEY", "SWITCH"), ("PAIR", "BUDGET")]}


def fkw(fam, i, p, attr, other="disjoint", **kw):
    """Level parameters shared by all families."""
    d = dict(p=p, attr=attr, other=other, np=[3, 4, 4, 5, 5][min(i, 4)], n=[3, 3, 4, 4, 5][min(i, 4)]); d.update(kw); return d


def defgoal(mods):
    names = [n for n, _ in mods]
    if len(names) == 1 and names[0] in ("PAIR", "ORDER", "CARRY"): return "none"
    return "reach"


def plan(task, split, idx, r):
    NL = 10 if task == 12 else 5; attr = r.choice(["colour", "shape"]); out = []
    P = [1, 2, 2, 3, 3]; P2 = [1, 1, 2, 2, 2]

    def lev(mods, i, **kw):
        d = dict(mods=mods, goal=kw.pop("goal", None) or defgoal(mods), skin="objects", rot=False); d.update(kw); return d
    for i in range(NL):
        if task == 1:
            fam = ENAB[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, P2[i], attr)), i))
        elif task == 2:
            fam = ENAB[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, [1, 2, 2, 2, 2][i], attr)), i, skin="full", rot=True))
        elif task == 3:
            a, b = COMBOS[split][idx % 3]; ms = {0: [a], 1: [b]}.get(i, [a, b])
            mods = [(n, fkw(n, i, 2, attr, "disjoint", tight=False)) for n in ms]
            out.append(lev(mods, i, goal=defgoal(mods) if len(mods) == 1 else "reach"))
        elif task == 4:
            fam = {"dev": [["KEY"], ["SWITCH"]][idx % 2], "val": ["EXCH"], "test": ["CARRY"]}[split]
            out.append(lev(mk(fam, **fkw(fam, i, P[i] if fam[0] != "EXCH" else min(2, P[i]), attr)), i))
        elif task == 5:
            fam = [["KEY"], ["SWITCH"], ["CARRY"]][["dev", "val", "test"].index(split)]
            mods = mk(fam, **fkw(fam, i, 2, attr, "conflict")) + [("BUDGET", {"tight": True, "slack": 3})]
            out.append(lev(mods, i, goal="reach"))
        elif task == 6:
            sw = i >= 2
            if split == "dev": fam = PAIRF["dev"][idx % 2]; mods = mk(fam, **fkw(fam, i, 2, attr if not sw else ("shape" if attr == "colour" else "colour"), "conflict" if sw else "disjoint"))
            elif split == "val": fam = [["ORDER"], ["EXCH"]][idx % 2]; mods = mk(fam, **fkw(fam, i, 2, attr, desc=sw, shift=1 if sw else 0))
            else: fam = [["CARRY"], ["COUNT"]][idx % 2]; mods = mk(fam, **fkw(fam, i, 2, attr if not sw else ("shape" if attr == "colour" else "colour"), "conflict" if sw else "disjoint", inv=1 if sw else 0))
            out.append(lev(mods, i))
        elif task == 7:
            if split == "dev": mods, goal = [], ["reach", "all"][idx % 2]
            elif split == "val": mods, goal = [], "minority"
            else: mods, goal = mk(["COUNT"], **fkw("COUNT", i, 1, attr)), r.choice(["all", "minority"])
            out.append(lev(mods, i, goal=goal))
        elif task == 8:
            fam = (ENAB[split] + NOVEL[split])[idx % 4]; late = i >= 3
            out.append(lev(mk(fam, **fkw(fam, i, [1, 2, 2, 2, 2][i], attr)), i, skin="full" if late else "objects", rot=late, vert="flip" if late else "ep"))
        elif task == 9:
            fam = NOVEL[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, 2, attr)), i))
        elif task == 10:
            fam = [["KEY"], ["SWITCH"]][idx % 2] if split == "dev" else ["EXCH"] if split == "val" else ["COUNT"]
            out.append(lev(mk(fam, **fkw(fam, i, [1, 2, 2, 2, 2][i], attr)), i, goal="reach", decoys=2 if i else 1))
        elif task == 11:
            surf = {"dev": [["KEY"], ["SWITCH"], ["KEY"], ["SWITCH"], ["KEY", "SWITCH"]], "val": [["SWITCH"], ["KEY"], ["EXCH"], ["EXCH"], ["EXCH", "KEY"]],
                    "test": [["KEY"], ["SWITCH"], ["COUNT"], ["COUNT"], ["KEY", "COUNT"]]}[split]
            if idx % 2: surf = surf[1:2] + surf[0:1] + surf[2:]
            fam = surf[i]; out.append(lev(mk(fam, **fkw(fam, i, 1 if len(fam) > 1 else 2, attr)), i))
        elif task == 12:
            fam = NOVEL[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, 2, attr)), i, grow=False))
        elif task == 13:
            fam = PAIRF[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, 2, "shape" if idx % 4 < 2 else "colour", "conflict", shift=(idx // 2) % 2)), i))
        elif task == 14:
            fam = PAIRF[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, 2, attr, "agree" if i < 2 else "conflict")), i))
        elif task == 15:
            fam = PAIRF2[split][idx % 2]; out.append(lev(mk(fam, **fkw(fam, i, 1, attr, any=True, nk=2 + (i > 1), nd=2)), i, rot=True))
        elif task == 16:
            fam = PAIRF[split][idx % 2]; neg = i >= 3
            out.append(lev(mk(fam, **fkw(fam, i, 2, attr, "conflict" if neg else "disjoint", shift=1 if neg else 0)), i))
    return out


# ---------------------------------------------------------------------------------------------------------------- game
class Game:
    def __init__(self, eid, build=True):
        self.eid = eid; self.task, self.idx, self.split = parse_id(eid)
        r = random.Random(seed_of(eid, "ep")); self.ep = new_style(r)
        self.spec = plan(self.task, self.split, self.idx, random.Random(seed_of(eid, "plan"))); self.NL = len(self.spec)
        self.levels = []; lo_tab = [4, 6, 8, 10, 12, 12, 12, 12, 12, 12]
        for i, sp in enumerate(self.spec):
            lo = 8 if self.task == 12 else lo_tab[i]; best = None
            for t in range(150):
                lv = make_level(eid, i, sp, self.ep, t)
                if lv is None: continue
                if lo <= lv.opt <= lo + 30: best = lv; break
                if best is None or abs(lv.opt - lo) < abs(best.opt - lo): best = lv
            if best is None: raise RuntimeError("no solvable level %s/%d" % (eid, i))
            self.levels.append(best)
        self.done = 0; self.state = "NOT_FINISHED"; self.used = 0; self._lvl = None; self._won = None; self.restart()

    def restart(self):
        lv = self.levels[min(self.done, self.NL - 1)]; self.cur = lv.init_state(); self.used = 0; self._lvl = self.done
        if self.state == "GAME_OVER": self.state = "NOT_FINISHED"

    def actions(self): return [1, 2, 3, 4]

    def step(self, cmd):
        self._won = None; o = self._step(cmd)
        if self._won is not None: o["penult"] = "".join("%x" % v for row in self._won for v in row)
        return o

    def _step(self, cmd):
        p = cmd.split(); lv = self.levels[min(self.done, self.NL - 1)]
        if p[0] == "R":
            if self.state != "WIN": self.state = "NOT_FINISHED"; self.restart()
            return self.obs()
        if self.state != "NOT_FINISHED": return self.obs()
        k = int(p[1]) if p[0] == "A" else 6
        if k not in DIRS: return self.obs()
        self.used += 1; ns, status = lv.adv(self.cur, k); self.cur = ns
        if status == 1:
            self.done += 1
            if self.done >= self.NL: self.state = "WIN"; return self.obs()
            self._won = self.render(lv)
            self.restart(); return self.obs()
        if status == 2 or self.used >= lv.life: self.state = "GAME_OVER"
        return self.obs()

    def render(self, lv=None):
        lv = lv or self.levels[min(self.done, self.NL - 1)]; D = Drawer(lv); st = self.cur
        lv.draw(st, D); sty = self.ep
        for i in range(self.NL): D.rect(2 + 4 * i, 0, 2, 2, sty.on if i < self.done else sty.off)
        return D.g

    def obs(self):
        g = self.render()
        return {"state": self.state, "levels": self.done, "win": self.NL, "actions": self.actions(), "h": 64, "w": 64,
                "grid": "".join("%x" % v for row in g for v in row)}


# ---------------------------------------------------------------------------------------------------------------- CLICK modality
# Env ids cogc-<task>-<idx>: the same abstract mechanisms (plan() is shared with cog-*) played by clicking objects (ACTION6, "C x y").
# Objects are solid 3x3-pattern shapes at size 1 (3x3 px) or 2 (6x6 px) in an 8x8 px cell on a plain background.
CS, OX, OY, GX, GY = 8, 4, 5, 7, 6
CSH = {"sq": ["###", "###", "###"], "plus": [".#.", "###", ".#."], "ell": ["#..", "#..", "###"], "tee": ["###", ".#.", ".#."],
       "tri": ["#..", "##.", "###"], "U": ["#.#", "#.#", "###"], "z": ["##.", ".#.", ".##"], "ring": ["###", "#.#", "###"]}
CPOOL = ["sq", "plus", "ell", "tee", "tri", "U", "z"]       # 'ring' is reserved (plates unlit, EXCH token): never a pairing shape
_cmc = {}


def cmask(shape, size, rot):
    k = (shape, size, rot % 4)
    if k not in _cmc:
        m = CSH[shape]
        for _ in range(rot % 4): m = ["".join(m[2 - x][y] for x in range(3)) for y in range(3)]
        _cmc[k] = [(x * size + i, y * size + j) for y in range(3) for x in range(3) if m[y][x] == "#" for i in range(size) for j in range(size)]
    return _cmc[k]


def ccenter(c): return OX + c[0] * CS + CS // 2, OY + c[1] * CS + CS // 2


class CDrawer:
    def __init__(s, lv): s.lv = lv; s.g = [[lv.sty.bg] * 64 for _ in range(64)]

    def rect(s, x0, y0, w, h, col):
        for y in range(max(0, y0), min(64, y0 + h)):
            for x in range(max(0, x0), min(64, x0 + w)): s.g[y][x] = col

    def org(s, c): return OX + c[0] * CS, OY + c[1] * CS

    def obj(s, c, col, shape, size, rot=0):
        x0, y0 = s.org(c); o = 1 if size == 2 else 2
        for (x, y) in cmask(shape, size, rot): s.g[y0 + o + y][x0 + o + x] = col

    def frame(s, c, col):
        x0, y0 = s.org(c); s.rect(x0, y0, CS, 1, col); s.rect(x0, y0 + CS - 1, CS, 1, col); s.rect(x0, y0, 1, CS, col); s.rect(x0 + CS - 1, y0, 1, CS, col)

    def pips(s, c, k, col):
        x0, y0 = s.org(c)
        for i in range(k): s.g[y0 + 2 + 2 * (i // 3)][x0 + 2 + 2 * (i % 3)] = col

    def hand(s, col, shape, rot):
        for (x, y) in cmask(shape, 1, rot): s.g[55 + y][2 + x] = col

    def bar(s, frac, col): s.rect(2, 62, max(0, round(60 * frac)), 2, col)


class CLay:
    def __init__(s, r): s.r = r; s.occ = set()

    def alloc(s):
        f = [(x, y) for y in range(GY) for x in range(GX) if (x, y) not in s.occ]
        if not f: return None
        c = s.r.choice(f); s.occ.add(c); return c


def crot(r, rot): return r.randrange(4) if rot else 0


def cpair(r, sty, shapes, p, attr, other, shift, rot, slot, big_actor):
    """(colour, shape, size, rot) of p actors and p targets; actor j and target j share `attr`; the roles always differ by size
    (which role is big is drawn per level); the other attribute is disjoint / agree / conflict as in pair_styles."""
    cols = rotl(sty.cols, 3 * slot)[:]; shp = rotl(shapes, 4 * slot)[:]; r.shuffle(cols); r.shuffle(shp)
    cs = (shift + 1) % p; ks, gs = [], []; asz = 2 if big_actor else 1
    for j in range(p):
        for lst, a, o, sz in ((ks, j, j, asz), (gs, j, {"agree": j, "conflict": (j - cs) % p, "disjoint": p + j}[other], 3 - asz)):
            col, sh = (cols[a % 6], shp[o % 7]) if attr == "colour" else (cols[o % 6], shp[a % 7])
            lst.append((col, sh, sz, crot(r, rot)))
    return ks, gs


class CMod:
    gating = 0
    def __init__(s, **kw): s.kw = kw; s.slot = 0; s.big = True; s.cells = []
    def place(s, L, r, sty, shapes): return True
    def init(s): return 0
    def tick(s, st): return st
    def click(s, st, c, ms): return st
    def post(s, st, old, new): return st
    def dead(s, st): return False
    def done(s, st): return True
    def full(s, st): return True
    def opened(s, st): return False
    def draw(s, st, ms, D): pass
    def lure(s): return None


class CKey(CMod):
    """Click the key (it turns 'used'); afterwards a click on the gate with a matching used key opens it (changes colour).
    A gate clicked without its key does nothing. any=True: any of several different keys opens any gate."""
    gating = 1

    def place(s, L, r, sty, shapes):
        kw = s.kw; s.sty = sty; s.any = kw.get("any", False); s.shift = kw.get("shift", 0); s.p = p = kw["p"]; rot = kw.get("rot")
        if s.any:
            nk = kw.get("nk", 2); cols = rotl(sty.cols, 3 * s.slot); shp = rotl(shapes, 4 * s.slot); ksz = 2 if s.big else 1
            s.ks = [(cols[j % 6], shp[j], ksz, crot(r, rot)) for j in range(nk)]; s.gs = [(cols[nk % 6], shp[nk], 3 - ksz, 0)] * p
            s.decst = [(cols[j % 6], shp[(j + 1) % nk], ksz, crot(r, rot)) for j in range(kw.get("nd", 2))]
        else: s.ks, s.gs = cpair(r, sty, shapes, p, kw.get("attr", "colour"), kw.get("other", "disjoint"), s.shift, rot, s.slot, s.big); s.decst = []
        s.kc = [L.alloc() for _ in s.ks]; s.gc = [L.alloc() for _ in s.gs]; s.dec = [L.alloc() for _ in s.decst]
        s.cells = s.kc + s.gc + s.dec
        return None not in s.cells

    def init(s): return (0, 0)

    def click(s, st, c, ms):
        picked, op = st
        if c in s.kc: return (picked | 1 << s.kc.index(c), op)
        if c in s.gc:
            g = s.gc.index(c)
            if any((picked >> j) & 1 and (s.any or (j + s.shift) % s.p == g) for j in range(len(s.ks))): return (picked, op | 1 << g)
        return st

    def full(s, st): return st[1] == (1 << len(s.gc)) - 1
    def opened(s, st): return st[1] != 0

    def draw(s, st, ms, D):
        for g, c in enumerate(s.gc):
            col, sh, sz, rot = s.gs[g]; D.obj(c, s.sty.on if (st[1] >> g) & 1 else col, sh, sz, rot)
        for j, c in enumerate(s.kc):
            col, sh, sz, rot = s.ks[j]; D.obj(c, s.sty.off if (st[0] >> j) & 1 else col, sh, sz, rot)
        for c, (col, sh, sz, rot) in zip(s.dec, s.decst): D.obj(c, col, sh, sz, rot)

    def lure(s): return s.ks[0][0], s.gs[0][1], s.gs[0][2]


class CSwitch(CKey):
    """Clicking a switch toggles its bridge (reversible; the pressed switch shows a frame). any=True: the nk different switches
    open the bridges in order (open bridges = number of pressed switches)."""
    def init(s): return 0

    def omask(s, st):
        if s.any: return (1 << bin(st).count("1")) - 1
        m = 0
        for j in range(len(s.ks)):
            if (st >> j) & 1: m ^= 1 << ((j + s.shift) % s.p)
        return m

    def click(s, st, c, ms): return st ^ (1 << s.kc.index(c)) if c in s.kc else st
    def full(s, st): return s.omask(st) == (1 << len(s.gc)) - 1
    def opened(s, st): return s.omask(st) != 0

    def draw(s, st, ms, D):
        om = s.omask(st)
        for g, c in enumerate(s.gc):
            col, sh, sz, rot = s.gs[g]; D.obj(c, s.sty.on if (om >> g) & 1 else col, sh, sz, rot)
        for j, c in enumerate(s.kc):
            col, sh, sz, rot = s.ks[j]; D.obj(c, col, sh, sz, rot)
            if (st >> j) & 1: D.frame(c, s.sty.acc)
        for c, (col, sh, sz, rot) in zip(s.dec, s.decst): D.obj(c, col, sh, sz, rot)


class CBudget(CMod):
    """Every click that hits an object costs one unit of the visible gauge (the only exception to 'unresponsive = no change');
    refuel items add units; 0 = GAME_OVER. Clicks on empty background are free."""
    def __init__(s, **kw): CMod.__init__(s, **kw); s.active = False; s.f0 = 0; s.k = 0; s.cap = 1

    def place(s, L, r, sty, shapes): s.sty = sty; s.rs = (sty.cols[-1], shapes[-1], 1); return True
    def init(s): return (s.f0, 0)
    def tick(s, st): return (st[0] - 1, st[1]) if s.active else st
    def dead(s, st): return s.active and st[0] <= 0

    def click(s, st, c, ms):
        if s.active and c in s.cells and not (st[1] >> s.cells.index(c)) & 1: return (st[0] + s.k, st[1] | 1 << s.cells.index(c))
        return st

    def calibrate(s, lv, opt0, r):
        s.active = True; s.cells = []; s.cap = 1
        if s.kw.get("tight") or opt0 < 8: s.f0 = opt0 + s.kw.get("slack", 3); s.cap = s.f0; return
        s.f0 = int(0.6 * opt0); s.k = opt0 // 2 + 2
        for _ in range(2):
            c = lv.lay.alloc()
            if c is not None: s.cells.append(c)
        s.cap = s.f0 + s.k * len(s.cells)

    def draw(s, st, ms, D):
        for j, c in enumerate(s.cells):
            if not (st[1] >> j) & 1: D.obj(c, s.rs[0], s.rs[1], s.rs[2])
        if s.active: D.bar(max(0, st[0]) / s.cap, s.sty.bar)


class CMatch(CMod):
    """Click two items with the same value of `attr`: both disappear; a mismatch only moves the selection frame."""
    def place(s, L, r, sty, shapes):
        kw = s.kw; s.sty = sty; p = max(2, kw.get("p", 2)); s.n = 2 * p; attr = kw.get("attr", "colour")
        cols = rotl(sty.cols, 3 * s.slot)[:]; shp = rotl(shapes, 4 * s.slot)[:]; r.shuffle(cols); r.shuffle(shp)
        s.cls = [j // 2 for j in range(s.n)]; oth = [((j + 1) // 2) % p for j in range(s.n)]; s.st = []
        for j in range(s.n):
            a, o = s.cls[j], oth[j]; col, sh = (cols[a], shp[o]) if attr == "colour" else (cols[o], shp[a])
            s.st.append((col, sh, 2, crot(r, kw.get("rot"))))
        s.cells = [L.alloc() for _ in range(s.n)]
        return None not in s.cells

    def init(s): return (0, -1)

    def click(s, st, c, ms):
        if c not in s.cells: return st
        j = s.cells.index(c); rem, pend = st
        if (rem >> j) & 1 or pend == j: return st
        if pend >= 0 and s.cls[pend] == s.cls[j]: return (rem | 1 << j | 1 << pend, -1)
        return (rem, j)

    def done(s, st): return st[0] == (1 << s.n) - 1

    def draw(s, st, ms, D):
        for j, c in enumerate(s.cells):
            if (st[0] >> j) & 1: continue
            col, sh, sz, rot = s.st[j]; D.obj(c, col, sh, sz, rot)
            if st[1] == j: D.frame(c, s.sty.acc)


class COrder(CMod):
    """Click the items in order of their area (ascending or descending); a wrong click resets the progress (frames vanish)."""
    def place(s, L, r, sty, shapes):
        kw = s.kw; s.sty = sty; n = kw.get("n", 3); by = {}
        for sh in CPOOL + ["ring"]:
            for sz in (1, 2): by.setdefault(len(cmask(sh, sz, 0)), []).append((sh, sz))
        ar = sorted(r.sample(sorted(by), n)); rank = list(range(n))
        if kw.get("desc"): rank = rank[::-1]
        cols = r.sample(sty.cols, n); s.items = []
        for j in range(n): sh, sz = r.choice(by[ar[j]]); s.items.append((L.alloc(), cols[j], sh, sz, rank[j], crot(r, kw.get("rot"))))
        s.n = n; s.cells = [it[0] for it in s.items]
        return None not in s.cells

    def init(s): return 0

    def click(s, st, c, ms):
        if c not in s.cells: return st
        rk = s.items[s.cells.index(c)][4]
        return st + 1 if rk == st else (st if rk < st else 0)

    def done(s, st): return st == s.n

    def draw(s, st, ms, D):
        for (c, col, sh, sz, rk, rot) in s.items:
            D.obj(c, col, sh, sz, rot)
            if rk < st: D.frame(c, s.sty.acc)


class CCarry(CMod):
    """Click an item to take it (it moves to the hand slot, bottom-left; clicking another item swaps), click the matching container."""
    def place(s, L, r, sty, shapes):
        kw = s.kw; s.sty = sty; s.p = p = kw.get("p", 1); s.shift = kw.get("shift", 0)
        s.ks, s.gs = cpair(r, sty, shapes, p, kw.get("attr", "colour"), kw.get("other", "disjoint"), s.shift, kw.get("rot"), s.slot, s.big)
        s.kc = [L.alloc() for _ in range(p)]; s.gc = [L.alloc() for _ in range(p)]; s.cells = s.kc + s.gc
        return None not in s.cells

    def init(s): return (-1, tuple(code(c) for c in s.kc))

    def click(s, st, c, ms):
        car, pos = st; cd = code(c)
        if c in s.gc and car >= 0 and (car + s.shift) % s.p == s.gc.index(c):
            pos = list(pos); pos[car] = -2; return (-1, tuple(pos))
        if cd in pos:
            j = pos.index(cd); pos = list(pos)
            if car >= 0: pos[car] = cd
            pos[j] = -1; return (j, tuple(pos))
        return st

    def done(s, st): return all(v == -2 for v in st[1])

    def draw(s, st, ms, D):
        for g, c in enumerate(s.gc): col, sh, sz, rot = s.gs[g]; D.obj(c, col, sh, sz, rot)
        for j, v in enumerate(st[1]):
            if v >= 0: col, sh, sz, rot = s.ks[j]; D.obj((v // 16, v % 16), col, sh, sz, rot)
        if st[0] >= 0: col, sh, sz, rot = s.ks[st[0]]; D.hand(col, sh, rot)


class CExch(CMod):
    """Pads swap their colour with the token (big ring) when clicked (conservation); a gate opens when clicked while the token has
    the gate's colour (shift=1: the colour of the other gate)."""
    gating = 1

    def place(s, L, r, sty, shapes):
        kw = s.kw; s.sty = sty; s.p = p = kw["p"]; s.shift = kw.get("shift", 0)
        cols = rotl(sty.cols, 3 * s.slot)[:]; r.shuffle(cols); s.gcol = cols[:p]; s.t0 = cols[p]; spare = cols[(p + 1) % 6]
        s.padcol = s.gcol + [spare]; r.shuffle(s.padcol); s.shape = r.choice(shapes); s.padsz = 1 if s.big else 2
        s.pc = [L.alloc() for _ in s.padcol]; s.gc = [L.alloc() for _ in range(p)]; s.tc = L.alloc(); s.cells = s.pc + s.gc + [s.tc]
        return None not in s.cells

    def init(s): return (s.t0, tuple(s.padcol), 0)

    def click(s, st, c, ms):
        t, pc, op = st
        if c in s.pc:
            j = s.pc.index(c); pc = list(pc); pc[j], t = t, pc[j]; return (t, tuple(pc), op)
        if c in s.gc:
            g = s.gc.index(c)
            if t == s.gcol[(g + s.shift) % s.p]: return (t, pc, op | 1 << g)
        return st

    def full(s, st): return st[2] == (1 << s.p) - 1
    def opened(s, st): return st[2] != 0

    def draw(s, st, ms, D):
        for g, c in enumerate(s.gc): D.obj(c, s.sty.on if (st[2] >> g) & 1 else s.gcol[g], "sq", 3 - s.padsz)
        for j, c in enumerate(s.pc): D.obj(c, st[1][j], s.shape, s.padsz)
        D.obj(s.tc, st[0], "ring", 2)

    def lure(s): return s.gcol[0], s.shape, 3 - s.padsz


class CCount(CMod):
    """Click plates to toggle them (ring <-> square); the door shows k pips and is open (hollow, recoloured) iff exactly k plates are
    lit (inv=1: exactly k unlit). The goal click works only while the door is open."""
    gating = 1

    def place(s, L, r, sty, shapes):
        kw = s.kw; s.sty = sty; s.np = kw.get("np", 5); s.inv = kw.get("inv", 0); kneed = r.randint(3, s.np - 1)
        s.k = s.np - kneed if s.inv else kneed; cols = rotl(sty.cols, 3 * s.slot); s.dcol, s.pcol = cols[0], cols[1]
        s.pc = [L.alloc() for _ in range(s.np)]; s.gc = [L.alloc()]; s.shape0 = shapes[0]; s.cells = s.pc + s.gc
        return None not in s.cells

    def init(s): return 0
    def op(s, st): c = bin(st).count("1"); return (s.np - c if s.inv else c) == s.k
    def click(s, st, c, ms): return st ^ (1 << s.pc.index(c)) if c in s.pc else st
    def full(s, st): return s.op(st)
    def opened(s, st): return s.op(st)

    def draw(s, st, ms, D):
        c = s.gc[0]
        if s.op(st): D.obj(c, s.sty.on, "ring", 2)
        else: D.obj(c, s.dcol, "sq", 2); D.pips(c, s.k, s.sty.bg)
        for j, p in enumerate(s.pc): D.obj(p, s.pcol, "sq" if (st >> j) & 1 else "ring", 1)

    def lure(s): return s.pcol, s.shape0, 1


class CDecoy(CMod):
    """Inert objects: 'effect' is framed while the real gate is open (effect of the cause); 'echo' changes colour each time the
    state of the real mechanism changes (correlated with its trigger clicks). Clicking a decoy never does anything."""
    def place(s, L, r, sty, shapes):
        s.sty = sty; s.link = s.kw["link"]; s.kinds = s.kw["kinds"]; lure = s.link.lure()
        s.styl = [(lure[0], lure[1], lure[2]) if k == "effect" else (lure[0], r.choice(shapes), 3 - lure[2]) for k in s.kinds]
        s.cells = [L.alloc() for _ in s.kinds]
        return None not in s.cells

    def init(s): return 0
    def post(s, st, old, new): return st ^ 1 if "echo" in s.kinds and old[s.kw["idx"]] != new[s.kw["idx"]] else st

    def draw(s, st, ms, D):
        for c, k, (col, sh, sz) in zip(s.cells, s.kinds, s.styl):
            if k == "echo": D.obj(c, s.sty.acc if st & 1 else col, sh, sz)
            else:
                D.obj(c, col, sh, sz)
                if s.link.opened(ms[s.kw["idx"]]): D.frame(c, s.sty.acc)


class CGoalClick(CMod):
    """Goal object: its click completes the level, but only when every gating module is fully open."""
    def place(s, L, r, sty, shapes): s.sty = sty; s.c = L.alloc(); s.st = (sty.goal, r.choice(shapes), r.choice([1, 2])); s.cells = [s.c]; return s.c is not None
    def init(s): return 0
    def click(s, st, c, ms): return 1 if c == s.c and all(m.full(ms[i]) for i, m in s.links) else st
    def done(s, st): return st == 1
    def draw(s, st, ms, D): D.obj(s.c, s.st[0], s.st[1], s.st[2])


class CGoalItems(CMod):
    """Goal to infer: click all items ('all') or only the items of the minority colour ('minority'); items disappear when clicked."""
    def place(s, L, r, sty, shapes):
        s.sty = sty; mode = s.kw.get("mode", "all"); cols = r.sample(sty.cols, 2); sh = r.sample(shapes, 7); sz = r.choice([1, 2])
        if mode == "all": spec = [(cols[j % 2], sh[j], 1) for j in range(r.choice([4, 5]))]
        else: spec = [(cols[0], sh[j], 0) for j in range(r.choice([3, 4]))] + [(cols[1], sh[j], 1) for j in range(4)]
        s.items = [(L.alloc(), a, b, need) for (a, b, need) in spec]; s.sz = sz
        s.cells = [it[0] for it in s.items]; s.need = sum(1 << j for j, it in enumerate(s.items) if it[3])
        return None not in s.cells

    def init(s): return 0
    def click(s, st, c, ms): return st | 1 << s.cells.index(c) if c in s.cells else st
    def done(s, st): return st & s.need == s.need

    def draw(s, st, ms, D):
        for j, (c, col, sh, _) in enumerate(s.items):
            if not (st >> j) & 1: D.obj(c, col, sh, s.sz)


CMODS = {"KEY": CKey, "SWITCH": CSwitch, "BUDGET": CBudget, "PAIR": CMatch, "EXCH": CExch, "ORDER": COrder, "CARRY": CCarry, "COUNT": CCount}


def cadapt(name, kw):
    """Parameters of the avatar plan adapted so that the click versions need 4..30 clicks."""
    if name == "KEY": kw["p"] = 3 if kw.get("any") else min(3, kw.get("p", 1) + 1)
    elif name == "SWITCH":
        if kw.get("any"): kw["p"] = kw["nk"] = 3
        else: kw["p"] = min(4, kw.get("p", 1) + 2)
    elif name in ("EXCH", "CARRY"): kw["p"] = min(3, kw.get("p", 1) + 1)
    elif name == "ORDER": kw["n"] = kw.get("n", 3) + 1
    elif name == "COUNT": kw["np"] = kw.get("np", 3) + 2
    return kw


class CLevel:
    def init_state(s): return tuple(m.init() for m in s.mods)
    def setacts(s): s.acts = sorted({c for m in s.mods for c in m.cells})

    def adv(s, ms, cell):
        ms = tuple(m.tick(v) for m, v in zip(s.mods, ms))
        new = tuple(m.click(v, cell, ms) for m, v in zip(s.mods, ms))
        new = tuple(m.post(v, ms, new) for m, v in zip(s.mods, new))
        if all(m.done(v) for m, v in zip(s.mods, new)): return new, 1
        if any(m.dead(v) for m, v in zip(s.mods, new)): return new, 2
        return new, 0

    def solve(s, limit=300000):
        s0 = s.init_state(); par = {s0: None}; q = deque([s0])
        while q:
            st = q.popleft()
            for c in s.acts:
                ns, status = s.adv(st, c)
                if status == 2 or ns in par: continue
                par[ns] = (st, c)
                if status == 1:
                    path = []; cur = ns
                    while par[cur] is not None: cur, c2 = par[cur]; path.append(c2)
                    return len(path), path[::-1]
                q.append(ns)
            if len(par) > limit: return None
        return None

    def frame(s, ms):
        D = CDrawer(s)
        for m, v in zip(s.mods, ms): m.draw(v, ms, D)
        return D.g

    def cell_at(s, x, y):
        cx, cy = (x - OX) // CS, (y - OY) // CS
        return (cx, cy) if 0 <= cx < GX and 0 <= cy < GY and x >= OX and y >= OY and (cx, cy) in s.cset else None


def make_clevel(eid, i, spec, ep, t):
    r = random.Random(seed_of(eid, "L", i, t)); sty = level_style(r, ep, spec["skin"], i)
    res_ = {sty.bg, sty.on, sty.off, sty.acc, sty.bar, sty.goal}
    if any(c in res_ for c in sty.cols):   # object colours must never collide with the response/background/goal colours
        sty = copy.copy(sty); pool = [c for c in range(16) if c not in res_]; r.shuffle(pool); sty.cols = pool[:6]
    shapes = CPOOL[:]; r.shuffle(shapes); mods = []
    for name, kw in spec["mods"]:
        kw = cadapt(name, dict(kw)); kw["rot"] = spec.get("rot", False); mods.append(CMODS[name](**kw))
    for k, m in enumerate(mods): m.slot = k; m.big = r.random() < 0.5
    L = CLay(r); lv = CLevel(); lv.sty = sty; lv.lay = L
    for m in mods:
        if not m.place(L, r, sty, shapes): return None
    gat = [(k, m) for k, m in enumerate(mods) if m.gating]; goal = spec.get("goal"); names = [n for n, _ in spec["mods"]]
    if goal == "reach" and not gat: goal = "all" if not any(n in ("PAIR", "ORDER", "CARRY") for n in names) else None
    if goal == "reach":
        gc = CGoalClick(); gc.links = gat; mods.append(gc)
    elif goal in ("all", "minority"): mods.append(CGoalItems(mode=goal))
    for m in mods[len(spec["mods"]):]:
        if not m.place(L, r, sty, shapes): return None
    if spec.get("decoys") and gat:
        mods.append(CDecoy(link=gat[0][1], idx=gat[0][0], kinds=["effect", "echo"][:spec["decoys"]]))
        if not mods[-1].place(L, r, sty, shapes): return None
    lv.mods = mods; lv.setacts(); lv.cset = set(lv.acts)
    s0 = lv.init_state()
    if all(m.done(v) for m, v in zip(mods, s0)): return None
    bud = [m for m in mods if isinstance(m, CBudget)]
    res = lv.solve()
    if res is None: return None
    if bud:
        bud[0].calibrate(lv, res[0], r); lv.setacts(); lv.cset = set(lv.acts)
        res = lv.solve()
        if res is None: return None
    lv.opt, lv.path = res; lv.life = max(120, 8 * lv.opt + 40)
    return lv


class CGame:
    def __init__(self, eid):
        self.eid = eid; self.task, self.idx, self.split = parse_id(eid)
        r = random.Random(seed_of(eid, "ep")); self.ep = new_style(r)
        self.spec = plan(self.task, self.split, self.idx, random.Random(seed_of(eid, "plan"))); self.NL = len(self.spec); self.levels = []
        for i, sp in enumerate(self.spec):
            best = None
            for t in range(24):
                lv = make_clevel(eid, i, sp, self.ep, t)
                if lv is None: continue
                if 4 <= lv.opt <= 30: best = lv; break
                if best is None or abs(lv.opt - 4) < abs(best.opt - 4): best = lv
            if best is None: raise RuntimeError("no solvable level %s/%d" % (eid, i))
            self.levels.append(best)
        self.done = 0; self.state = "NOT_FINISHED"; self.used = 0; self._won = None; self.restart()

    def restart(self):
        self.cur = self.levels[min(self.done, self.NL - 1)].init_state(); self.used = 0
        if self.state == "GAME_OVER": self.state = "NOT_FINISHED"

    def actions(self): return [6]

    def step(self, cmd):
        self._won = None; o = self._step(cmd)
        if self._won is not None: o["penult"] = "".join("%x" % v for row in self._won for v in row)
        return o

    def _step(self, cmd):
        p = cmd.split(); lv = self.levels[min(self.done, self.NL - 1)]
        if p[0] == "R":
            if self.state != "WIN": self.state = "NOT_FINISHED"; self.restart()
            return self.obs()
        if self.state != "NOT_FINISHED" or p[0] != "C" or len(p) < 3: return self.obs()   # A k: no movement exists, ignored
        x, y = int(p[1]), int(p[2]); self.used += 1; cell = lv.cell_at(x, y); status = 0
        if cell is not None: self.cur, status = lv.adv(self.cur, cell)
        if status == 1:
            self.done += 1
            if self.done >= self.NL: self.state = "WIN"; return self.obs()
            self._won = self.render(lv); self.restart(); return self.obs()
        if status == 2 or self.used >= lv.life: self.state = "GAME_OVER"
        return self.obs()

    def render(self, lv=None):
        lv = lv or self.levels[min(self.done, self.NL - 1)]; g = lv.frame(self.cur); sty = self.ep
        for i in range(self.NL):
            for y in range(2):
                for x in range(2): g[y][2 + 4 * i + x] = sty.on if i < self.done else sty.off
        return g

    def obs(self):
        g = self.render()
        return {"state": self.state, "levels": self.done, "win": self.NL, "actions": self.actions(), "h": 64, "w": 64,
                "grid": "".join("%x" % v for row in g for v in row)}


def make_game(eid): return CGame(eid) if eid.startswith("cogc-") else Game(eid)


def selftest_click(quick):
    t0 = time.time(); bad = 0; tot = 0; short = 0; nlev = 0; idxs = [0, 6, 9] if quick else range(NIDX); mx = 0
    for task in range(1, 17):
        for idx in idxs:
            eid = "cogc-%02d-%d" % (task, idx); tot += 1
            try:
                g = CGame(eid); opts = [lv.opt for lv in g.levels]; g2 = CGame(eid)
                assert g.obs() == g2.obs() and opts == [lv.opt for lv in g2.levels] and [lv.path for lv in g.levels] == [lv.path for lv in g2.levels], "non deterministic"
                assert len(opts) == g.NL == (10 if task == 12 else 5) and all(2 <= o <= 30 for o in opts), "opt range %s" % opts
                short += sum(o < 4 for o in opts); nlev += len(opts); mx = max(mx, max(opts))
                assert g.actions() == [6] and g.obs()["actions"] == [6]
                # blank-background click, non-click commands: no change
                o0 = g.obs()
                for cmd in ("C 0 40", "C 63 63", "A 1", "A 4", "A 6"): assert g.step(cmd)["grid"] == o0["grid"], "blank click changed the frame " + cmd
                # replay of the internal shortest solution through the protocol (click at object centres)
                pen = 0
                for lv in g.levels:
                    for c in lv.path:
                        x, y = ccenter(c); o = g2.step("C %d %d" % (x, y)); assert o["state"] != "GAME_OVER", "solution died"
                    pen += "penult" in o
                assert o["state"] == "WIN" and o["levels"] == g.NL, "replay did not win: %s" % o["state"]
                assert pen == g.NL - 1, "penult count %d" % pen
                for lv in g.levels:
                    # (a) a state change is always a visible pixel change; (b) 4-connected components == objects in the initial frame
                    s0 = lv.init_state(); seen = {s0}; q = deque([s0]); n = 0
                    while q and n < 12:
                        st = q.popleft(); n += 1; f0 = lv.frame(st)
                        for c in lv.acts:
                            ns, status = lv.adv(st, c)
                            if ns != st and status != 1:   # (a completing click starts the next level)
                                assert lv.frame(ns) != f0, "state change without pixel change (obj %s)" % (c,)
                            if ns not in seen and status == 0: seen.add(ns); q.append(ns)
                    f = lv.frame(s0); bg = lv.sty.bg; comp = 0; vis = set()
                    for yy in range(OY, 54):
                        for xx in range(64):
                            if f[yy][xx] != bg and (xx, yy) not in vis:
                                comp += 1; stack = [(xx, yy)]; vis.add((xx, yy))
                                while stack:
                                    a, b = stack.pop()
                                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                                        u, v = a + da, b + db
                                        if OY <= v < 54 and 0 <= u < 64 and (u, v) not in vis and f[v][u] == f[yy][xx]: vis.add((u, v)); stack.append((u, v))
                    assert comp == len(lv.acts), "components %d != objects %d" % (comp, len(lv.acts))
                # random click agent, 300 steps (half uniformly random pixels, half object-cell centres)
                rr = random.Random(seed_of(eid, "rand")); g3 = CGame(eid); last = 0; fields = {"state", "levels", "win", "actions", "h", "w", "grid"}
                for _ in range(300):
                    if rr.random() < 0.02 or g3.state == "GAME_OVER": cmd = "R"
                    elif rr.random() < 0.5: cmd = "C %d %d" % (rr.randrange(64), rr.randrange(64))
                    else: x, y = ccenter((rr.randrange(GX), rr.randrange(GY))); cmd = "C %d %d" % (x, y)
                    o = g3.step(cmd)
                    assert fields <= set(o) and o["h"] == o["w"] == 64 and len(o["grid"]) == 4096 and max(int(ch, 16) for ch in o["grid"]) < 16 and o["actions"] == [6]
                    assert o["levels"] >= last; last = o["levels"]
                print("%s %-4s opt=%s" % (eid, g.split, opts))
            except Exception as e:
                bad += 1; print("FAIL", eid, repr(e)[:200])
    for task in (1, 5, 10, 16):
        eid = "cogc-%02d-%d" % (task, 9 if task % 2 else 0)
        import subprocess
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), eid], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=dict(os.environ, COG_ORACLE="1"))
        out, err = p.communicate("C 10 10\nA 1\nR\nC 3 3\nQ\n", timeout=120); lines = out.strip().split("\n")
        if not (len(lines) == 5 and all(json.loads(l)["h"] == 64 and json.loads(l)["actions"] == [6] for l in lines) and "optimal" in err and "grid" not in err):
            bad += 1; print("FAIL protocol", eid, err[:100])
    print("click selftest: %d envs, %d failures, levels with opt<4: %d/%d, max opt %d, %.0fs" % (tot, bad, short, nlev, mx, time.time() - t0)); return bad


def main():
    game = make_game(sys.argv[1])
    if os.environ.get("COG_ORACLE") == "1":
        print(json.dumps({"oracle": game.eid, "optimal": [lv.opt for lv in game.levels]}), file=sys.stderr, flush=True)
    print(json.dumps(game.obs()), flush=True)
    for line in sys.stdin:
        parts = line.split()
        if not parts: continue
        if parts[0] == "Q": break
        try: print(json.dumps(game.step(line.strip())), flush=True)
        except Exception as e: print(json.dumps({"error": repr(e)[:200]}), flush=True)


# ---------------------------------------------------------------------------------------------------------------- selftest
def selftest(quick=False):
    import subprocess
    t0 = time.time(); bad = 0; tot = 0; stats = {}
    idxs = [0, 6, 9] if quick else range(NIDX)
    for task in range(1, 17):
        for idx in idxs:
            eid = "cog-%02d-%d" % (task, idx); tot += 1
            try:
                g = Game(eid); opts = [lv.opt for lv in g.levels]
                g2 = Game(eid); assert g.obs() == g2.obs() and opts == [lv.opt for lv in g2.levels], "non deterministic"
                assert len(opts) == g.NL and all(o > 0 for o in opts)
                # replay the internal shortest solutions through the real protocol
                pen = 0
                for i, lv in enumerate(g.levels):
                    for a in lv.path:
                        o = g2.step("A %d" % a)
                        assert o["state"] != "GAME_OVER", "solution died"
                    pen += "penult" in o
                assert o["state"] == "WIN" and o["levels"] == g.NL, "replay did not win: %s" % o["state"]
                assert pen == g.NL - 1, "penult count %d" % pen
                # random agent, 300 steps
                rr = random.Random(seed_of(eid, "rand")); g3 = Game(eid); last = 0; fields = {"state", "levels", "win", "actions", "h", "w", "grid"}
                for _ in range(300):
                    cmd = "R" if rr.random() < 0.02 or g3.state == "GAME_OVER" else "A %d" % rr.choice([1, 2, 3, 4, 5])
                    o = g3.step(cmd)
                    assert fields <= set(o) and o["h"] == o["w"] == 64 and len(o["grid"]) == 4096 and max(int(ch, 16) for ch in o["grid"]) < 16
                    assert o["levels"] >= last; last = o["levels"]
                stats.setdefault(task, []).append((g.ep.av, g.ep.bg))
                print("%s %-4s opt=%s%s" % (eid, g.split, opts, "" if True else ""))
            except Exception as e:
                bad += 1; print("FAIL", eid, repr(e)[:200])
    # line protocol through a subprocess (one env per task)
    for task in range(1, 17):
        eid = "cog-%02d-%d" % (task, 9 if task % 2 else 0)
        p = subprocess.Popen([sys.executable, os.path.abspath(__file__), eid], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             env=dict(os.environ, COG_ORACLE="1"))
        out, err = p.communicate("A 1\nA 2\nR\nC 3 3\nQ\n", timeout=120); lines = out.strip().split("\n")
        ok = len(lines) == 5 and all(json.loads(l)["h"] == 64 for l in lines) and "optimal" in err and "grid" not in err
        if not ok: bad += 1; print("FAIL protocol", eid, err[:100])
    print("distinct (avatar,bg) colour pairs per task over %d envs: %s" % (len(list(idxs)), {t: len(set(v)) for t, v in stats.items()}))
    print("selftest: %d envs, %d failures, %.0fs" % (tot, bad, time.time() - t0)); return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        q = "--quick" in sys.argv; rc = 0
        if "--click-only" not in sys.argv: rc |= selftest(q)
        sys.exit(1 if (rc | (1 if selftest_click(q) else 0)) else 0)
    main()
