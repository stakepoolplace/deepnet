"""V19 DEV-01 : monde développemental minimal « DevGrid » (instrument ; indépendant de cogd). Grille 6×6, une main (au repos en (0,0) au début de chaque situation, aucune entité en (0,0)), des entités, 5 actions élémentaires (haut, bas, gauche, droite, SAISIR/LÂCHER).
W1 : 3 blocs, 2 plots, 1 lampe, 1 horloge. W2 : 3 blocs, 3 plots, lampe, horloge, 1 portail ; formes NOUVELLES (disjointes de W1). Les « genres » sont cachés à l'agent ; seules (forme, couleur, position, lit, ouvert) sont observables.
Dynamique : SAISIR sur un bloc l'attache à la main (il suit tous les déplacements) ; LÂCHER le relâche ; lâcher sur un plot l'allume (définitivement). Spontané : la lampe s'allume/s'éteint (p = 0,06/pas), la couleur de l'horloge change tous les 5 pas,
le vent déplace un bloc libre d'une case (p = 0,03/pas). W2 : le portail s'ouvre quand ≥ 2 plots sont allumés. Aucune règle n'est fournie à l'agent."""
import random
S = 6
CFG = {"decoys": False, "random_start": False}
MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0)]
class Grid:
    def __init__(self, world, wseed):
        self.decoys = bool(CFG.get("decoys")) and world == "W2"; self.world = world; r = random.Random(wseed * 7919 + (0 if world == "W1" else 1)); self.kinds = ["block", "pad", "lamp", "ticker"] + (["gate"] if world == "W2" else []) + (["fakepad", "fakeblock"] if self.decoys else []); base = 0 if world == "W1" else 50
        self.shape = dict(zip(self.kinds, r.sample(range(base, base + 50), len(self.kinds)))); self.nb = 3; self.np = 2 if world == "W1" else 3
        if self.decoys: self.shape["fakepad"] = Grid("W1", wseed).shape["pad"]      # apparence connue (plot de W1), fonction différente (inerte)
    def reset(self, lseed):
        r = random.Random(lseed); self.r = r; cells = [(x, y) for x in range(S) for y in range(S) if (x, y) != (0, 0)]; r.shuffle(cells); self.ents = []
        def add(kind): x, y = cells.pop(); self.ents.append({"id": len(self.ents), "kind": kind, "shape": self.shape[kind], "color": r.randrange(10), "x": x, "y": y, "lit": 0, "open": 0})
        for _ in range(self.nb): add("block")
        for _ in range(self.np): add("pad")
        add("lamp"); add("ticker")
        if self.world == "W2": add("gate")
        if self.decoys: add("fakepad"); add("fakeblock")
        self.hand = ((r.randrange(S), r.randrange(S)) if CFG.get("random_start") else (0, 0)); self.grip = None; self.t = 0
    def obs(self):
        return {"hand": self.hand, "grip": self.grip is not None, "gripid": self.grip, "ents": [{k: e[k] for k in ("id", "shape", "color", "x", "y", "lit", "open")} for e in self.ents]}
    def step(self, a):
        self.t += 1; r = self.r
        if a < 4:
            dx, dy = MOVES[a]; self.hand = (min(S - 1, max(0, self.hand[0] + dx)), min(S - 1, max(0, self.hand[1] + dy)))
            if self.grip is not None: b = self.ents[self.grip]; b["x"], b["y"] = self.hand
        else:
            if self.grip is None:
                for e in self.ents:
                    if e["kind"] in ("block", "fakeblock") and (e["x"], e["y"]) == self.hand: self.grip = e["id"]; break
            else:
                gk = self.ents[self.grip]["kind"]; self.grip = None
                for e in self.ents:
                    if gk == "block" and e["kind"] == "pad" and (e["x"], e["y"]) == self.hand: e["lit"] = 1
        for e in self.ents:
            if e["kind"] == "lamp" and r.random() < 0.06: e["lit"] ^= 1
            if e["kind"] == "ticker" and self.t % 5 == 0: e["color"] = (e["color"] + 1) % 10
        if r.random() < 0.03:
            fr = [e for e in self.ents if e["kind"] == "block" and e["id"] != self.grip]
            if fr:
                e = r.choice(fr); dx, dy = r.choice(MOVES); e["x"] = min(S - 1, max(0, e["x"] + dx)); e["y"] = min(S - 1, max(0, e["y"] + dy))
        if self.world == "W2" and sum(e["lit"] for e in self.ents if e["kind"] == "pad") >= 2:
            for e in self.ents:
                if e["kind"] == "gate": e["open"] = 1
    def goal(self, target="lit"):
        """INSTRUMENT : le but d'évaluation est-il atteint ? « lit » : un plot allumé ; « open » : portail ouvert (W2)."""
        return any(e["lit"] for e in self.ents if e["kind"] == "pad") if target == "lit" else any(e["open"] for e in self.ents if e["kind"] == "gate")
    def kind_of(self, shape):
        for k, s in self.shape.items():
            if s == shape: return k
