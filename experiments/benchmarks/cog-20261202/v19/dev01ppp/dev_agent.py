"""V19 DEV-01 : agents développementaux. Prédispositions documentées dans ARCHITECTURE_V19.md. Aucune règle de mécanisme ; aucune catégorie « porte/clé/bloc » : les entités sont des formes.
Perception : détecteur d'événements générique (changement de position, de couleur, d'état lit/ouvert d'une entité ; contact main-entité ; saisie). Contrôlabilité : un type d'événement est contrôlable si sa fréquence dépend du contexte d'action
(action, saisie, contact) bien plus que de son absence. Compétences = options (initiation implicite, politique en boucle fermée, terminaison par événement observable) ; graphe abstrait de transitions sur σ = (saisie, forme sous la main, plots allumés par l'agent, ouvertures).
Conditions : A (aléatoire + répétition), B (A + mémoire de séquences rejouées en boucle ouverte), C (compétences + exploration par comptes sur le graphe), D (C + choix par progrès d'apprentissage), P (compétences prédéfinies : plafond),
Cnolib (bibliothèque supprimée), Crand (même nombre de macros aléatoires)."""
import random, collections, math
import numpy as np
from dev_world import Grid, S, MOVES
class Done(Exception): pass
def under(obs, ignore=None):
    """formes des entités sous la main (hors bloc saisi) : tuple trié, ou None."""
    sh = tuple(sorted({e["shape"] for e in obs["ents"] if (e["x"], e["y"]) == obs["hand"] and e["id"] != obs.get("gripid")}))
    return sh or None
def detect(o0, o1, a):
    ev = []; m0 = {e["id"]: e for e in o0["ents"]}
    for e in o1["ents"]:
        p = m0[e["id"]]
        if (p["x"], p["y"]) != (e["x"], e["y"]): ev.append(("pos", e["shape"]))
        if p["color"] != e["color"]: ev.append(("color", e["shape"]))
        if p["lit"] != e["lit"]: ev.append(("lit", e["shape"], e["lit"]))
        if p["open"] != e["open"]: ev.append(("open", e["shape"]))
    if o1["hand"] != o0["hand"]:
        u = under(o1)
        for sh in (u or ()): ev.append(("hand_on", sh))
    if o1["grip"] and not o0["grip"]:
        g = next(e for e in o1["ents"] if e["id"] == o1["gripid"]); ev.append(("grip", g["shape"]))
    return ev
class Stats:
    """Contrôlabilité : contextes (a), (a, saisie), (a, saisie, contact)."""
    def __init__(self): self.N = 0; self.nc = collections.Counter(); self.K = collections.Counter(); self.kc = collections.Counter()
    def ctxs(self, o0, a): on = under(o0) is not None; g = o0["grip"]; return [("a", a), ("ag", a, g), ("agc", a, g, on)]
    def update(self, o0, a, ev):
        self.N += 1; cs = self.ctxs(o0, a)
        for c in cs: self.nc[c] += 1
        for s in set(ev):
            self.K[s] += 1
            for c in cs: self.kc[(s, c)] += 1
    def controllable(self, sig):
        K = self.K[sig]
        for (s, c), k in self.kc.items():
            if s != sig: continue
            n = self.nc[c]; nn = self.N - n
            if n < 20 or nn < 20 or k < 5: continue
            if k / n >= 3 * ((K - k) / nn) + 0.02: return True
        return False
class Core:
    def __init__(self, grid, rng, limit):
        self.g = grid; self.rng = rng; self.steps = 0; self.limit = limit; self.stats = Stats(); self.caused = set(); self.log = []; self.prof = {}; self.ablate = set()
    def layout(self): self.g.reset(self.rng.randrange(10 ** 9)); self.o = self.g.obs()
    def act(self, a):
        if self.steps >= self.limit: raise Done()
        o0 = self.o; self.g.step(a); self.o = self.g.obs(); ev = detect(o0, self.o, a); self.stats.update(o0, a, ev); self.steps += 1
        for e in ev:
            if e[0] == "lit" and e[2] == 1 and ("no_contact" in self.ablate or (a == 4 and o0["grip"] and not self.o["grip"] and e[1] in {x["shape"] for x in self.o["ents"] if (x["x"], x["y"]) == self.o["hand"]})): self.caused.add(e[1]); self.first_caused = getattr(self, 'first_caused', None) or self.steps    # lit au contact de la main lors d'un RELÂCHEMENT      # lit au contact de la main lors d'un LÂCHER : « causé par l'agent »
        if a == 4 and not o0["grip"]:
            u = under(o0)
            if u and len(u) == 1: p = self.prof.setdefault(u[0], [0, 0]); p[1] += 1; p[0] += int(self.o["grip"])
        self.log.append((self.steps, ev)); return ev
    def sigma(self):
        o = self.o; nl = sum(1 for e in o["ents"] if e["lit"] and e["shape"] in self.caused); no = sum(e["open"] for e in o["ents"]); return (o["grip"], under(o), nl, no)
def sgn(v): return (v > 0) - (v < 0)
class Reach:
    """Option REACH(forme) : politique tabulaire sur le déplacement relatif signé main→cible, apprise par essais ; cible = entité de la forme la plus proche parmi les moins « activées » (biais documenté : préférence pour les entités inchangées)."""
    def __init__(self, rng, optimal=False, absolute=False, nopref=False): self.absolute = absolute; self.nopref = nopref; self.Q = collections.defaultdict(lambda: [0.0] * 4); self.rng = rng; self.optimal = optimal; self.win = collections.deque(maxlen=20); self.trials = 0
    def target(self, o, shape):
        c = [e for e in o["ents"] if e["shape"] == shape and e["id"] != o.get("gripid")]
        if not c: return None
        if self.nopref: return self.rng.choice(c)
        c.sort(key=lambda e: (e["lit"] + e["open"], abs(e["x"] - o["hand"][0]) + abs(e["y"] - o["hand"][1]))); return c[0]
    def st(self, o, t):
        return (o["hand"], (t["x"], t["y"])) if self.absolute else (sgn(t["x"] - o["hand"][0]), sgn(t["y"] - o["hand"][1]))
    def act_for(self, o, t, eps):
        s = self.st(o, t)
        if self.optimal:
            if s[0] != 0: return 3 if s[0] > 0 else 2
            return 1 if s[1] > 0 else 0
        if self.rng.random() < eps: return self.rng.randrange(4)
        q = self.Q[s]; m = max(q); return self.rng.choice([i for i in range(4) if q[i] == m])
    def run(self, core, shape, eps=0.0, learn=False, H=15):
        t0 = self.target(core.o, shape)
        if t0 is None: return False
        tid = t0["id"]
        for _ in range(H):
            o = core.o; t = next(e for e in o["ents"] if e["id"] == tid)
            if o["hand"] == (t["x"], t["y"]) : return True
            s = self.st(o, t); a = self.act_for(o, t, eps); core.act(a)
            if learn:
                o2 = core.o; t2 = next(e for e in o2["ents"] if e["id"] == tid); s2 = self.st(o2, t2); hit = o2["hand"] == (t2["x"], t2["y"])
                self.Q[s][a] += 0.3 * ((1.0 if hit else -0.02) + 0.9 * (0 if hit else max(self.Q[s2])) - self.Q[s][a])
        o = core.o; t = next(e for e in o["ents"] if e["id"] == tid); return o["hand"] == (t["x"], t["y"])
class Skill:
    def __init__(self, name, prog, nslots, event): self.name = name; self.prog = prog; self.nslots = nslots; self.event = event; self.classes = [set() for _ in range(nslots)]; self.verified = False; self.trials = 0; self.succ = 0; self.ev_shapes = set(); self.predef = False; self.world_shapes = set(); self.slot_prof = []; self.refuted = set(); self.partial = {}
class Lib:
    def __init__(self, reach): self.reach = reach; self.skills = {}; self.seen_shapes = set(); self.adapt = False; self.oracle = None; self.oracle_correct = {}
    def macro_actions(self, shapes, grip=False):
        """actions de niveau supérieur disponibles : primitive G, REACH(forme), et les compétences vérifiées — initiables seulement main libre (ensemble d'initiation appris : les gabarits sont vérifiés depuis un début de situation, main libre)."""
        acts = [("G",)] + [("R", s) for s in shapes]
        for sk in self.skills.values():
            if not sk.verified or grip: continue
            for tup in self.insts(sk, shapes):
                if self.oracle == "restrict" and self.oracle_correct.get(sk.name) != tup: continue
                acts.append(("S", sk.name, tup))
        return acts
    def insts(self, sk, shapes):
        """instanciations d'une compétence : par emplacement, formes présentes ∩ domaine appris (si non vide) ∩ domaines des sous-compétences utilisées à cet emplacement (héritage) ; si aucun domaine n'est présent (monde nouveau), toutes les formes présentes."""
        import itertools
        sh = set(shapes); allowed = []
        for i in range(sk.nslots):
            al = set(sh); own = {x for x in sk.classes[i] if x in sh}
            if own: al &= own
            for st in sk.prog:
                if st[0] == "S" and sk.prog is not None:
                    sub = self.skills.get(st[1])
                    if sub is None: continue
                    for j, sl in enumerate(st[2]):
                        if sl == i:
                            cl = {x for x in sub.classes[j] if x in sh}
                            if cl: al &= cl
            if self.adapt and sk.partial.get(i):
                pt = {x for x in sk.partial[i] if x in sh}
                if pt: al = al & pt or pt
            allowed.append(sorted(al or sh))
        return (t for t in itertools.product(*allowed) if not (self.adapt and t in sk.refuted))
    def run_macro(self, core, act, learn=False):
        """exécute une macro en boucle fermée ; retourne la liste des événements (cumul)."""
        ev = []
        if act[0] == "G": ev += core.act(4)
        elif act[0] == "R": ok = self.reach.run(core, act[1], 0.0 if not learn else 0.1); ev.append(("reach_ok", act[1], ok))
        else:
            sk = self.skills[act[1]]; b = act[2]
            for st in sk.prog:
                if st[0] == "G": ev += core.act(4)
                elif st[0] == "R": ev += [("reach", None)] if not self.reach.run(core, b[st[1]]) else []
                else: ev += self.run_macro(core, ("S", st[1], tuple(b[i] for i in st[2])))
        return ev
