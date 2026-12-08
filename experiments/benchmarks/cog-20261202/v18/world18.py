"""v17 : perception générique + traces d'événements pour le langage conceptuel.
Perception (fournie par le développeur, sans sémantique de jeu) : composantes connexes (8-voisinage) des pixels différents du fond (couleur la plus
fréquente), attributs {col, shp (hash du masque), w, h, n, x, y}. Rangées >= 60 ignorées (jauge de budget : change à chaque action).
Un événement = (état avant, clic sur une entité, état après). Aucune étiquette sémantique n'est fournie."""
import os, sys, random, json, hashlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import cogd_gen as G

CUT = 62   # v18 : la jauge occupe les rangées 62-63 ; v17 coupait à 60 et tronquait les objets de la main (rangées 56-61)
ATTRS = ("col", "shp", "w", "h", "n", "x", "y", "shpn", "shpr", "ori", "sz")

def _h(pat): return int(hashlib.md5(repr(sorted(pat)).encode()).hexdigest()[:6], 16)

def _norm(pat):
    my = min(p[0] for p in pat); mx = min(p[1] for p in pat); return {(y - my, x - mx) for y, x in pat}

def invariants(mask):
    """Primitives géométriques génériques : échelle entière, motif normalisé à l'échelle, classe de motif à rotation près, orientation."""
    pat = {(y, x) for y, x in mask}; h = max(p[0] for p in pat) + 1; w = max(p[1] for p in pat) + 1; sc = 1
    for s in (3, 2):
        if h % s == 0 and w % s == 0 and all(((y // s) * s + dy, (x // s) * s + dx) in pat for (y, x) in pat for dy in range(s) for dx in range(s)): sc = s; break
    if sc > 1: pat = {(y // sc, x // sc) for y, x in pat}
    pat = _norm(pat); imgs = []; cur = pat
    for k in range(4):
        imgs.append(_h(cur)); ph = max(p[0] for p in cur) + 1; cur = _norm({(x, ph - 1 - y) for y, x in cur})
    mn = min(imgs); return _h(pat), mn, imgs.index(mn), sc

def perceive(grid):
    cnt = {}
    for row in grid:
        for v in row: cnt[v] = cnt.get(v, 0) + 1
    bg = max(cnt, key=cnt.get); H = len(grid); W = len(grid[0]); seen = [[False] * W for _ in range(H)]; ents = []
    for y in range(min(H, CUT)):
        for x in range(W):
            if grid[y][x] == bg or seen[y][x]: continue
            st = [(y, x)]; seen[y][x] = True; px = []
            while st:
                cy, cx = st.pop(); px.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < min(H, CUT) and 0 <= nx < W and not seen[ny][nx] and grid[ny][nx] != bg: seen[ny][nx] = True; st.append((ny, nx))
            ys = [p[0] for p in px]; xs = [p[1] for p in px]; y0, x0 = min(ys), min(xs)
            cols = {}
            for (cy, cx) in px: cols[grid[cy][cx]] = cols.get(grid[cy][cx], 0) + 1
            col = max(cols, key=cols.get); mask = tuple(sorted((cy - y0, cx - x0) for cy, cx in px))
            shp = int(hashlib.md5(repr(mask).encode()).hexdigest()[:6], 16); shpn, shpr, ori, sz = invariants(mask)
            cy, cx = (min(ys) + max(ys)) // 2, (min(xs) + max(xs)) // 2
            # pixel to click: member nearest the bbox centre
            cl = min(px, key=lambda p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2)
            ents.append({"key": (cx // 4, cy // 4), "col": col, "shp": shp, "w": max(xs) - x0 + 1, "h": max(ys) - y0 + 1, "n": len(px), "x": x0, "y": y0, "shpn": shpn, "shpr": shpr, "ori": ori, "sz": sz, "click": (cl[1], cl[0])})
    return ents

def sig(e): return (e["col"], e["shp"], e["n"], e["w"], e["h"])

class Run:
    """Une partie cogd pilotée au clic ; produit des événements. nohand : l'affichage de la main/du jeton est supprimé (état latent)."""
    def __init__(self, eid, nohand=False):
        self.eid = eid; self.nohand = nohand
        if nohand: self._orig = G.DDrawer.hand; G.DDrawer.hand = lambda *a, **k: None
        self.g = G.DGame(eid)
        if nohand: G.DDrawer.hand = self._orig
        self.nohand = nohand
    def frame(self):
        if self.nohand:
            o = G.DDrawer.hand; G.DDrawer.hand = lambda *a, **k: None
            try: return self.g.render()
            finally: G.DDrawer.hand = o
        return self.g.render()
    def state(self): return perceive(self.frame())

def collect(eid, n_events, seed, nohand=False, policy="random"):
    """Journal d'événements d'un joueur aléatoire uniforme sur les entités visibles ; R après GAME_OVER."""
    rr = random.Random(seed); run = Run(eid, nohand); g = run.g; evs = []; life = 0; lvl = 0; hist = []
    while len(evs) < n_events:
        if g.state == "GAME_OVER": g.step("R"); life += 1; hist = []; continue
        if g.state == "WIN": break
        before = run.state()
        if not before: g.step("R"); life += 1; hist = []; continue
        c = rr.choice(before); lv0 = g.done
        o = g.step("C %d %d" % c["click"])
        after = run.state() if g.done == lv0 and g.state != "WIN" else []
        levelup = g.done != lv0 or g.state == "WIN"
        evs.append({"eid": eid, "level": lv0, "life": life, "before": before, "click": c["key"], "after": after, "levelup": levelup, "state": g.state})
        if levelup: hist = []
    return evs

def gate_keys(eid):
    """MESURE SEULEMENT (privilégié, jamais fourni à l'agent) : clés d'entités du niveau 0 qui sont des cibles « conditionnelles » du mécanisme (portes, coffres,
    ponts, conteneurs, éléments d'une séquence). Correspondance cellule -> entité la plus proche du centre de la cellule."""
    run = Run(eid); ents = run.state(); lv = run.g.levels[0]; cells = []
    for m in lv.mods:
        n = type(m).__name__
        if n in ("Key", "Switch", "Arm", "Inhib", "Transport"): cells += list(m.tc)
        elif n == "Unlock2": cells += list(m.tc) + list(m.gc)
        elif n == "Exch": cells += list(m.gc)
        elif n in ("Seq", "Match", "CountInh"): cells += list(m.cells)
    keys = set()
    for c in cells:
        cx, cy = G.ccenter(c) if hasattr(G, "ccenter") else (G.OX + c[0] * G.CS + G.CS // 2, G.OY + c[1] * G.CS + G.CS // 2)
        best = min(ents, key=lambda e: (e["x"] + e["w"] / 2 - cx) ** 2 + (e["y"] + e["h"] / 2 - cy) ** 2, default=None)
        if best is not None: keys.add(best["key"])
    return keys

def dedup(events, exclude=None):
    """Retire les expériences répétées à l'identique (même état perçu, même clic, mêmes deux clics précédents dans la vie) : le monde est déterministe,
    la répétition n'apporte aucune information et gonfle les statistiques (répétitions triviales)."""
    seen = set(); out = []; life = None; hist = []
    for e in events:
        lk = (e["eid"], e["level"], e["life"])
        if lk != life: life = lk; hist = []
        k = (frozenset((x["key"], x["col"], x["shp"], x["n"]) for x in e["before"]), e["click"], tuple(hist[-2:]), e["level"])
        hist.append(e["click"])
        e["_k"] = k
        if k in seen or (exclude and k in exclude): continue
        seen.add(k); out.append(e)
    return out

if __name__ == "__main__":
    ev = collect(sys.argv[1], 30, 1)
    for e in ev[:10]: print(e["level"], e["click"], len(e["before"]), len(e["after"]), e["levelup"])


def unique_split(stream_train, stream_test, n_train, n_test):
    """Entraînement : n_train premières expériences uniques du flux d'entraînement ; test : expériences uniques du flux de test **absentes de l'entraînement**."""
    tr = dedup(stream_train)[:n_train]; ks = {e["_k"] for e in tr}; te = dedup(stream_test, ks)[:n_test]; return tr, te
