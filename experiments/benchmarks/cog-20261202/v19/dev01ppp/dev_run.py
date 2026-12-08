"""V19 DEV-01 : boucles développementales, sondes d'évaluation, pipeline par graine. Usage : python3 dev_run.py <sortie.jsonl> <graine_min> <graine_max> [T1] [T2]."""
import sys, os, json, random, collections, copy, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from dev_world import Grid, S
from dev_agent import Core, Done, Reach, Lib, Skill, Stats, under, detect
H_EP = 80; K0 = 1; W0 = 300; HP = 60; NPROBE = 20
GOAL = {"W1": "lit", "W2": "open"}
class Mem:
    def __init__(self): self.seqs = collections.defaultdict(list); self.acts = collections.deque(maxlen=8)
def goal_event(ev, world):
    t = GOAL[world]
    return any(e[0] == t and (t != "lit" or e[2] == 1) for e in ev)
def shapes_present(o): return sorted({e["shape"] for e in o["ents"]})
def prog_of(path_acts):
    shp = []; 
    for a in path_acts:
        for s in ([a[1]] if a[0] == "R" else list(a[2]) if a[0] == "S" else []):
            if s not in shp: shp.append(s)
    prog = []
    for a in path_acts:
        if a[0] == "G": prog.append(("G",))
        elif a[0] == "R": prog.append(("R", shp.index(a[1])))
        else: prog.append(("S", a[1], tuple(shp.index(s) for s in a[2])))
    return prog, shp
def status(sk, tup, prof):
    """applicabilité d'une instance (assimilation structurelle) : « certaine » (domaine vérifié), « inapplicable » (profil de saisissabilité connu et contraire à celui du domaine de l'emplacement, ou instance réfutée), sinon « potentielle »."""
    if tup in sk.refuted: return "inapplicable"
    if all(tup[i] in sk.classes[i] for i in range(sk.nslots)): return "certain"
    for i, s in enumerate(tup):
        sp = sk.slot_prof[i] if i < len(sk.slot_prof) else None; pr = prof.get(s)
        if sp is not None and pr and pr[1] >= 2 and ((pr[0] / pr[1] >= .5) != sp): return "inapplicable"
    return "potential"
class SkillAgent:
    def __init__(self, kind, core, lib, rng): self.kind = kind; self.core = core; self.lib = lib; self.rng = rng; self.count = collections.Counter(); self.edges = collections.defaultdict(collections.Counter); self.err = collections.defaultdict(list); self.ctx = False; self.force = False
    def prio(self, a):
        if a[0] != "S": return 1
        st = status(self.lib.skills[a[1]], a[2], self.core.prof); return {"certain": 3, "potential": 2, "inapplicable": 0}[st]
    def modal(self, sig, act):
        c = self.edges.get((sig, act)); return c.most_common(1)[0][0] if c else None
    def choose(self, sig, acts):
        """Exploration par comptes sur le graphe abstrait, avec priorité aux nœuds les plus « avancés » (progression = saisie + 2·plots allumés par l'agent + 4·ouvertures) parmi les nœuds atteignables (≤ 4 macros) ayant une action sous-explorée."""
        prog = lambda s: int(s[0]) + 2 * s[2] + 4 * s[3]; low = lambda s: [a for a in acts if self.count[(s, a)] < K0]
        cand = []; seen = {sig}; front = collections.deque([(sig, [])])
        while front:
            s, path = front.popleft()
            if low(s): cand.append((prog(s), -len(path), s, path))
            if len(path) >= 4: continue
            for a in acts:
                nxt = self.modal(s, a)
                if nxt is None or nxt in seen: continue
                seen.add(nxt); front.append((nxt, path + [a]))
        if self.ctx and sig == (False, None, 0, 0):
            top = [a for a in low(sig) if self.prio(a) >= 2]
            if top: return self.rng.choice(top), None
        if self.force and sig == (False, None, 0, 0):
            top = [a for a in low(sig) if a[0] == "S" and self.lib.oracle_correct.get(a[1]) == a[2]]
            if top: return self.rng.choice(top), None
        if not cand: return self.rng.choice(acts), None
        cand.sort(key=lambda t: (t[0], t[1]), reverse=True); _, _, s, path = cand[0]
        if path: return path[0], path
        lo = low(sig)
        if self.ctx and lo: m = max(self.prio(a) for a in lo); lo = [a for a in lo if self.prio(a) == m]
        if self.kind == "D":
            def lp(a):
                e = self.err[(sig, a)]
                if len(e) < 4: return 1.0
                h = len(e) // 2; return abs(np.mean(e[:h]) - np.mean(e[h:]))
            sc = [(1.0 / (1 + self.count[(sig, a)]) + 2 * lp(a), a) for a in lo]; m = max(x for x, _ in sc); return self.rng.choice([a for x, a in sc if x == m]), None
        return self.rng.choice(lo), None
def verify(core, lib, tpl, world):
    """exécute le gabarit (liste d'actions avec formes) depuis le début d'un épisode ; True si l'événement cible survient."""
    ev = []
    for a in tpl["path"]: ev += lib.run_macro(core, a)
    return any(e[0] == tpl["event"][0] and (e[0] != "lit" or (e[2] == 1 and e[1] in core.caused)) for e in ev)
def develop(kind, grid, rng, limit, lib, mem, world, probe_every, probe_fn, state):
    """phase de développement (budget `limit` interactions) ; `state` : dict persistant (compétences en attente, rejets) ; retourne core."""
    core = Core(grid, rng, limit); core.caused = state.setdefault("caused", set()); core.prof = state.setdefault("prof", {}); fl = state.get("flags", {}); core.ablate = set(state.get("ablate", ())); agent = None; pend = state.setdefault("pending", {}); rej = state.setdefault("rejected", set()); acq = state.setdefault("acq", []); nextp = probe_every
    ag = SkillAgent(kind, core, lib, rng) if kind in ("C", "D", "P", "Cnolib", "Crand") else None
    if ag: ag.ctx = bool(fl.get("ctx")); ag.force = lib.oracle == "force"; lib.adapt = bool(fl.get("adapt"))
    prim = kind in ("A", "B")
    try:
        while True:
            core.layout(); ep0 = core.steps; sig0 = core.sigma(); hist = []
            if probe_fn and core.steps >= nextp: probe_fn(core.steps); nextp += probe_every
            if prim:
                seq = []
                if kind == "B" and mem.seqs and rng.random() < 0.3:
                    sg = rng.choice(list(mem.seqs)); seq = list(rng.choice(mem.seqs[sg]))
                last = None; rep = 0
                while core.steps - ep0 < H_EP:
                    a = seq.pop(0) if seq else (last if (last is not None and rep < 2 and rng.random() < 0.5) else rng.randrange(5)); rep = rep + 1 if a == last else 0; last = a
                    ev = core.act(a); mem.acts.append(a)
                    if kind == "B" and any(e[0] in ("lit", "open", "grip") and (e[0] != "lit" or e[2] == 1) for e in ev):
                        for e in ev:
                            if e[0] in ("lit", "open", "grip"): mem.seqs[e[0]].append(tuple(mem.acts))
                continue
            # --- agents à compétences
            if not lib.reach.mastered and core.steps >= W0 and not getattr(lib.reach, "gave_up", False):
                while not (lib.reach.trials >= 20 and len(lib.reach.win) >= 20 and np.mean(lib.reach.win) >= 0.85) and lib.reach.trials < 300:
                    core.layout(); sh = rng.choice(shapes_present(core.o)); ok = lib.reach.run(core, sh, eps=0.2, learn=True); lib.reach.win.append(ok); lib.reach.trials += 1
                lib.reach.mastered = np.mean(lib.reach.win) >= 0.85 if len(lib.reach.win) >= 20 else False
                if not lib.reach.mastered and lib.reach.trials >= 300: lib.reach.gave_up = True      # REACH non appris (ablation de coordonnées relatives) : exploration aléatoire ensuite
                if lib.reach.mastered: acq.append(("REACH", core.steps)); lib.seen_shapes |= set(shapes_present(core.o))
                continue
            if not lib.reach.mastered:
                for _ in range(H_EP):
                    if core.steps - ep0 >= H_EP: break
                    core.act(rng.randrange(5))
                continue
            lib.seen_shapes |= set(shapes_present(core.o))
            if fl.get("ctx") and not state.get("profiled_" + grid.world):
                state["profiled_" + grid.world] = True
                for s_ in shapes_present(core.o):
                    if core.prof.get(s_, [0, 0])[1] >= 2: continue
                    for _t in range(2):
                        core.layout(); lib.reach.run(core, s_); core.act(4)
                        if core.o["grip"]: core.act(4)
                continue
            # vérification / consolidation (un essai par épisode, depuis un début d'épisode)
            soft = state.setdefault("soft", {}); tpl = None; key = None
            if pend: key = next(iter(pend)); tpl = pend[key]
            elif fl.get("cons") and soft and state.setdefault("ep_count", 0) % 3 == 0:
                ks = list(soft)
                if fl["cons"] == "unif": key = min(ks, key=lambda k_: soft[k_]["n"])
                else:
                    def prog_(k_):
                        h = soft[k_]["hist"]
                        if len(h) < 4: return 9.0 - len(h)
                        m = len(h) // 2; return abs(np.mean(h[m:]) - np.mean(h[:m]))
                    key = rng.choice(ks) if rng.random() < 0.2 else max(ks, key=prog_)
                tpl = soft[key]
            state["ep_count"] = state.get("ep_count", 0) + 1
            if tpl is not None:
                if fl.get("simp") and not tpl.get("reduced"):
                    tpl["reduced"] = True; cur = list(tpl["path"])
                    for i in range(len(cur) - 1, -1, -1):
                        trial = cur[:i] + cur[i + 1:]
                        if not trial: continue
                        oks = 0
                        for _ in range(2): core.layout(); oks += int(verify(core, lib, {"path": trial, "event": tpl["event"]}, world))
                        if oks == 2: cur = trial
                    tpl["path"] = cur; tpl["len"] = len(cur)
                core.layout(); ok = verify(core, lib, tpl, world); tpl["n"] += 1; tpl["ok"] += int(ok); tpl.setdefault("hist", []).append(int(ok)); n_, k_ = tpl["n"], tpl["ok"]
                promote = reject = False
                if fl.get("rel") or fl.get("cons"):
                    if n_ >= 5 and k_ / n_ >= 0.8: promote = True
                    elif n_ >= 10 and k_ / n_ >= 0.7: promote = True
                    elif n_ >= 5 and k_ / n_ < 0.4 and not fl.get("cons"): reject = True
                    elif n_ >= 10 and not fl.get("cons"): reject = True
                    elif fl.get("cons") and n_ >= 20 and k_ / n_ < 0.5: reject = True
                    if fl.get("cons") and not promote and not reject and n_ >= 5 and key in pend: soft[key] = pend.pop(key)      # candidat partiellement reproduit : conservé pour consolidation
                    elif fl.get("rel") and not fl.get("cons") and not promote and not reject and n_ >= 5 and n_ < 10: pass
                else:
                    if n_ >= 5: promote = (k_ >= 4); reject = not promote
                if promote or reject:
                    state.setdefault("funnel", []).append((tpl["event"][0], n_, k_, tpl["t"], core.steps, len(tpl["path"]), [(x[0], (x[1] if x[0] == 'R' else (x[2] if x[0] == 'S' else None))) for x in tpl["path"]]))
                    pend.pop(key, None); soft.pop(key, None)
                    if promote:
                        prog, shp = prog_of(tpl["path"]); name = "K%d" % (len(lib.skills) + 1); sk = Skill(name, prog, len(shp), tpl["event"][0]); sk.verified = True
                        for i, s in enumerate(shp): sk.classes[i].add(s)
                        sk.ev_shapes.add(tpl["event"][1]); sk.world_shapes = set(shapes_present(core.o)); sk.slot_prof = [((lambda p: (p[0] / p[1] >= .5) if p and p[1] >= 2 else None)(core.prof.get(next(iter(sk.classes[i])), None))) for i in range(sk.nslots)]; sk.rel = (k_, n_); lib.skills[name] = sk; acq.append((name, core.steps, tpl["event"][0], len(tpl["path"])))
                    else: rej.add(key)
                continue
            sig = core.sigma(); path = None; zero = 0
            while core.steps - ep0 < H_EP:
                acts = lib.macro_actions(shapes_present(core.o), core.o["grip"])
                if path: a = path.pop(0)
                else: a, path = ag.choose(sig, acts); path = (path[1:] if path else None)
                if not any(a == b for b in acts): path = None; a = rng.choice(acts)
                _s0 = core.steps; pred = ag.modal(sig, a); ev = lib.run_macro(core, a, learn=False); hist.append(a); sig2 = core.sigma()
                zero = (zero + 1) if core.steps == _s0 else 0
                if zero >= 20: break      # garde : macros sans interaction répétées (p. ex. main déjà sur la cible en départ aléatoire)
                ag.count[(sig, a)] += 1; ag.edges[(sig, a)][sig2] += 1; ag.err[(sig, a)].append(float(pred != sig2))
                trig = [e for e in ev if (e[0] == "grip") or (e[0] == "lit" and e[2] == 1 and e[1] in core.caused) or e[0] == "open"]
                succ = False
                if a[0] == "S":      # CORRECTIF (erratum DEV-01) : le succès d'une instance est testé sur TOUS les événements de la macro, pas seulement le premier
                    sk = lib.skills[a[1]]; succ = any(e[0] == sk.event and (e[0] != "lit" or (e[2] == 1 and e[1] in core.caused)) for e in ev)
                    if succ:
                        e1 = next(e for e in ev if e[0] == sk.event); sk.ev_shapes.add(e1[1])
                        st_ = getattr(sk, "succ_t", None)
                        if st_ is None: st_ = sk.succ_t = collections.Counter()
                        st_[a[2]] += 1
                        if (not fl.get("pure")) or st_[a[2]] >= 2:      # extension de domaine seulement après 2 succès de la même instance (pureté)
                            for j, s_ in enumerate(a[2]): sk.classes[j].add(s_)
                if trig and sig2 != sig and not succ:
                    e0 = trig[0]
                    covered = any(k.event == e0[0] for k in lib.skills.values()) or any(p["event"][0] == e0[0] for p in pend.values())
                    path_acts = (list(hist[-6:]) if fl.get("hist") else shortest(ag, sig0, sig2, hist)); key = tuple(path_acts)
                    if path_acts and len(path_acts) <= (6 if fl.get("hist") else 4) and not covered and key not in rej and key not in state.setdefault("soft", {}): pend[key] = {"path": path_acts, "event": e0, "n": 0, "ok": 0, "t": core.steps, "len": len(path_acts)}
                if a[0] == "S" and fl.get("adapt"):
                    sk_ = lib.skills[a[1]]
                    if succ: sk_.fails = {k_: v_ for k_, v_ in getattr(sk_, "fails", {}).items() if k_ != a[2]}
                    else:
                        sk_.fails = getattr(sk_, "fails", {}); sk_.fails[a[2]] = sk_.fails.get(a[2], 0) + 1
                        if sk_.fails[a[2]] >= 3: sk_.refuted.add(a[2])      # réfutation après 3 échecs (un échec isolé peut venir d'un REACH interrompu)
                    for st_ in sk_.prog:
                        if st_[0] == "S" and st_[1] in lib.skills and any(e[0] == lib.skills[st_[1]].event for e in ev):
                            for slot in st_[2]: sk_.partial.setdefault(slot, set()).add(a[2][slot])
                sig = sig2
    except Done: pass
    return core
def shortest(ag, sig0, sigT, hist):
    """plus court chemin dans le graphe observé de σ(début d'épisode) à σ(courant) ; repli : historique de l'épisode (≤ 4 dernières macros)."""
    front = collections.deque([(sig0, [])]); seen = {sig0}
    while front:
        s, p = front.popleft()
        for (s1, a), c in list(ag.edges.items()):
            if s1 != s: continue
            n = c.most_common(1)[0][0]
            if n in seen: continue
            seen.add(n); p2 = p + [a]
            if n == sigT: return p2
            if len(p2) < 5: front.append((n, p2))
    return hist[-4:]
def probe(kind, lib, mem, world, wseed, seed, target="lit", n=NPROBE):
    rng = random.Random(seed * 31 + 5); ok = 0
    for i in range(n):
        g = Grid(world, wseed); core = Core(g, rng, 10 ** 9); core.layout(); core.caused = set(); steps = 0
        sks = [s for s in lib.skills.values() if s.verified and s.event == target] if kind not in ("A", "B") else []
        try:
            if kind == "A":
                for _ in range(HP): core.act(rng.randrange(5))
            elif kind == "B":
                seqs = mem.seqs.get(target, []); seq = list(rng.choice(seqs)) if seqs else []
                for _ in range(HP): core.act(seq.pop(0) if seq else rng.randrange(5))
            else:
                while core.steps < HP:
                    if core.o["grip"] and kind not in ("A", "B"): core.act(4); continue
                    if sks and lib.reach.mastered:
                        sh = shapes_present(core.o); fit = [s_ for s_ in sks if all({x for x in s_.classes[j] if x in sh} for j in range(s_.nslots))]
                        sk = rng.choice(fit or sks); bl = list(lib.insts(sk, sh)) or [tuple(rng.choice(sh) for _ in range(sk.nslots))]; b = rng.choice(bl); lib.run_macro(core, ("S", sk.name, b))
                    elif lib.reach.mastered:
                        sh = shapes_present(core.o); a = rng.choice(lib.macro_actions(sh, core.o["grip"])); lib.run_macro(core, a)
                    else: core.act(rng.randrange(5))
        except Done: pass
        ok += int(g.goal(target))
    return ok / n
def truth_ctrl(sig, grid):
    k = grid.kind_of(sig[1])
    return {"hand_on": True, "grip": k == "block", "pos": k == "block", "lit": k == "pad", "open": k == "gate", "color": False}.get(sig[0], False) if sig[0] != "lit" or sig[2] == 1 else None
def classify(core, grid):
    tp = fp = fn = tn = 0
    for sig, K in core.stats.K.items():
        if K < 5: continue
        t = truth_ctrl(sig, grid)
        if t is None: continue
        c = core.stats.controllable(sig); tp += c and t; fp += c and not t; fn += (not c) and t; tn += (not c) and not t
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
def run_seed2(seed, T1=8000, T2=8000, pe2=500, w1flags=None, variants=tuple(os.environ.get('VARS','').split(',')) if os.environ.get('VARS') else ("A1", "B1", "Rand", "C1", "D1", "E1", "P", "Xrestrict", "Xforce")):
    """Même développement W1 (agent C de DEV-01) pour toutes les conditions d'une graine ; chaque condition repart d'une copie de la fin de W1."""
    rng = random.Random(seed * 1009 + sum(map(ord, "C"))); reach = Reach(rng); reach.mastered = False; lib = Lib(reach); mem = Mem(); state = {"flags": dict(w1flags or {})}
    g1 = Grid("W1", seed); t0 = time.time(); core1 = develop("C", g1, rng, T1, lib, mem, "W1", 10 ** 9, None, state); p1 = probe("C", lib, mem, "W1", seed, seed + 77, "lit")
    lit = [s for s in lib.skills.values() if s.event == "lit"]; grip = [s for s in lib.skills.values() if s.event == "grip"]
    res = {"seed": seed, "shapes2": dict(Grid("W2", seed).shape), "avail": {"reach": bool(lib.reach.mastered), "grip": bool(grip), "lit": bool(lit), "lit_nslots": [s.nslots for s in lit], "grip_nslots": [s.nslots for s in grip], "lit_prog_len": [len(s.prog) for s in lit]}, "p1": p1, "acq1": list(state.get("acq", [])), "secs1": round(time.time() - t0, 1), "cls1": classify(core1, g1)}
    snap = (copy.deepcopy(lib), copy.deepcopy(mem), copy.deepcopy(state)); g2ref = Grid("W2", seed)
    for vk in variants:
        t0 = time.time(); vlib, vmem, vstate = copy.deepcopy(snap); vstate["flags"] = {}; kind = "C"
        if vk in ("B1", "B1b"): r2 = Reach(random.Random(seed + (3 if vk == "B1" else 13))); r2.mastered = False; vlib, vmem, vstate = Lib(r2), Mem(), {"caused": set()}
        elif vk == "Rand":
            rl = Lib(Reach(random.Random(seed + 4))); rl.reach.mastered = False; rr = random.Random(seed + 9)
            for j in range(len(snap[0].skills)):
                prog = [rr.choice([("R", 0), ("G",), ("R", 1)]) for _ in range(rr.choice([3, 4]))]; sk = Skill("X%d" % j, prog, 2, "none"); sk.verified = True; rl.skills["X%d" % j] = sk
            vlib, vmem, vstate = rl, Mem(), {"caused": set()}
        elif vk == "P":
            rp = Reach(random.Random(seed + 5), optimal=True); rp.mastered = True; pl = Lib(rp)
            for nm, prog, ns, ev_ in (("P1", [("R", 0), ("G",)], 1, "grip"), ("P2", [("R", 0), ("G",), ("R", 1), ("G",)], 2, "lit")):
                sk = Skill(nm, prog, ns, ev_); sk.verified = True; sk.predef = True; pl.skills[nm] = sk
            pl.skills["P1"].classes[0].add(g2ref.shape["block"]); pl.skills["P2"].classes[0].add(g2ref.shape["block"]); pl.skills["P2"].classes[1].add(g2ref.shape["pad"]); [s_.world_shapes.update(g2ref.shape.values()) for s_ in pl.skills.values()]; vlib, vmem, vstate = pl, Mem(), {"caused": set()}
        elif vk == "C1": vstate["flags"] = {"ctx": True}
        elif vk == "D1": vstate["flags"] = {"adapt": True}
        elif vk == "E1": vstate["flags"] = {"ctx": True, "adapt": True}
        elif vk in ("Xrestrict", "Xforce"): vlib.oracle = "restrict" if vk == "Xrestrict" else "force"
        for sk in vlib.skills.values():     # tuples « corrects » pour les diagnostics instrumentés (jamais fournis aux conditions autonomes)
            if sk.event == "lit" and sk.nslots == 2: vlib.oracle_correct[sk.name] = (g2ref.shape["block"], g2ref.shape["pad"])
            if sk.event == "grip" and sk.nslots == 1: vlib.oracle_correct[sk.name] = (g2ref.shape["block"],)
        rng2 = random.Random(seed * 77 + sum(map(ord, vk))); g2 = Grid("W2", seed); p2 = []; first = {}; orig = vlib.run_macro
        def wrapped(self, core, act, learn=False, _orig=Lib.run_macro, _first=first, _vl=vlib):
            if act[0] == "S" and _vl.oracle_correct.get(act[1]) == act[2] and "t" not in _first: _first["t"] = core.steps
            if act[0] == "S": _first["n_skill"] = _first.get("n_skill", 0) + 1
            _first["n_macro"] = _first.get("n_macro", 0) + 1
            return _orig(self, core, act, learn)
        import types; vlib.run_macro = types.MethodType(wrapped, vlib)
        core2 = develop(kind, g2, rng2, T2, vlib, vmem, "W2", pe2, lambda st: p2.append((st, probe(kind, vlib, vmem, "W2", seed, seed + 1000 + st, "lit"), probe(kind, vlib, vmem, "W2", seed, seed + 3000 + st, "open"))), vstate)
        p2.append((core2.steps, probe(kind, vlib, vmem, "W2", seed, seed + 2000, "lit"), probe(kind, vlib, vmem, "W2", seed, seed + 4000, "open")))
        keep = probe(kind, vlib, vmem, "W1", seed, seed + 5000, "lit") if vk not in ("B1", "Rand") else None
        res[vk] = {"p2": p2, "acq2": list(vstate.get("acq", [])), "cls2": classify(core2, g2), "first_correct": first.get("t"), "n_skill_macros": first.get("n_skill", 0), "n_macros": first.get("n_macro", 0), "p1_after": keep, "secs2": round(time.time() - t0, 1),
                  "lit_skills_w2": [(s.name, s.nslots, [sorted(c & set(g2.shape.values())) for c in s.classes]) for s in vlib.skills.values() if s.event == "lit"]}
    return res
def job(a):
    try: return run_seed2(*a)
    except Exception:
        import traceback; return {"seed": a[0], "ERR": traceback.format_exc()[-600:]}
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3]); T1 = int(sys.argv[4]) if len(sys.argv) > 4 else 6000; T2 = int(sys.argv[5]) if len(sys.argv) > 5 else 8000
    with Pool(int(os.environ.get("NP", 8))) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, [(sd, T1, T2) for sd in range(s0, s1 + 1)]): f.write(json.dumps(r, default=str) + "\n"); f.flush(); print("ok", r["seed"], "ERR" in r, flush=True)
