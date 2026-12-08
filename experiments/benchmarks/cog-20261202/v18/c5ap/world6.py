"""C5a′ : structures de mécanisme supplémentaires, sur le monde minimal de C5 (sous-classe de `world5.Chim`, code C5 inchangé).
 eq   : porte ouverte ssi propriété T égale (C5a).
 and  : condition conjointe sur deux propriétés : porte ouverte ssi T ET T2 égales (représentable : eq ∧ eq ∧ zone de main).
 conj : (pilote, NON retenu : la règle à lampe n'est pas générée par le moteur dans ce monde) condition conjointe : porte ouverte ssi propriété T égale ET la lampe est allumée (clic sur la lampe = changement local). Représentable (eq ∧ zone de main ∧ précondition `zR` de v17).
 ctx  : relation dépendante du contexte : propriété T1 si la porte est à gauche (x < 28), T2 sinon. NON représentable par une règle unique de L1 (une règle par région exigerait deux étages) : situation d'insuffisance du registre.
`dissoc` (INSTRUMENT) : le clic sépare le résultat vrai de celui d'au moins une rivale parmi {égalité de chaque propriété col/shpr/ori/shpn (sans lampe)}."""
import sys, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "c5")); sys.path.insert(0, os.path.join(HERE, "..", "..", "v17", "lang"))
import world5 as W5, langbench as B
RIV = W5.RIV
class Chim6(W5.Chim):
    def __init__(self, T, seed, struct="eq", T2=None, **kw):
        super().__init__(T if struct != "ctx" else T, seed, persist=True, **kw); self.struct = struct; self.T2 = T2; self.lit = False
        if struct == "ctx":      # la chimère est placée dans la région droite (x ≥ 28) où la propriété T2 s'applique ; sinon ctx se réduirait à eq
            occ = {(g["x"] // 4, g["y"] // 4) for g in list(self.actors.values()) + list(self.gates.values()) + self.neutral}; ch = [i for i in self.gates if i >= self.p]
            for k, i in enumerate(ch):      # chimères alternées : gauche (x < 28) puis droite (x ≥ 28)
                rng_c = range(2, 7) if k % 2 == 0 else range(7, 11); free = [(c, r) for c in rng_c for r in range(1, 6) if (c, r) not in occ]
                cell = free[0]; occ.add(cell); self.gates[i]["x"] = 4 * cell[0] + 2; self.gates[i]["y"] = 4 * cell[1] + 2
        self.lamp = B.mk(("l", 0), 3, 7, 1, 52, 12, 0) if struct == "conj" else None
        if self.lamp: self.lamp["shp"] = B.H("lamp"); self.lamp["shpn"] = B.H("lampn"); self.lamp["shpr"] = B.H("lampr"); self.lamp["col"] = 14
    def reset(self): super().reset(); self.lit = False
    def render(self):
        e = super().render()
        if self.lamp:
            l = dict(self.lamp); l["n"] = l["n"] + (2 if self.lit else 0); l["key"] = (l["x"] // 4, l["y"] // 4); e.append(l)
        return e
    def _true(self, a, g):
        if self.struct == "ctx": return self._match(a, g, self.T if g["x"] < 28 else self.T2)
        ok = self._match(a, g, self.T)
        if self.struct == "and": return ok and self._match(a, g, self.T2)
        return ok and (self.lit if self.struct == "conj" else True)
    def click(self, key):
        if self.lamp and (self.lamp["x"] // 4, self.lamp["y"] // 4) == key:
            if self.lit: return False
            self.lit = True; return True
        for j, a in self.actors.items():
            if (a["x"] // 4, a["y"] // 4) == key: self.hand = j; return False
        for j, g in self.gates.items():
            if (g["x"] // 4, g["y"] // 4) == key and j not in self.opened:
                ok = self.hand >= 0 and self._true(self.actors[self.hand], g)
                if ok: self.hand = -1; self.opened.add(j)
                return bool(ok)
        return False
    def dissoc(self, key):
        if self.hand < 0: return False
        for j, g in self.gates.items():
            if (g["x"] // 4, g["y"] // 4) == key and j not in self.opened:
                a = self.actors[self.hand]; t = self._true(a, g)
                return any(self._match(a, g, r) != t for r in RIV)
        return False
    def true_outcome(self, hand, lit, gate_idx):
        h0, l0 = self.hand, self.lit; self.hand, self.lit = hand, lit; o = self._true(self.actors[hand], self.gates[gate_idx]); self.hand, self.lit = h0, l0; return o
    def lamp_key(self): return (self.lamp["x"] // 4, self.lamp["y"] // 4) if self.lamp else None
