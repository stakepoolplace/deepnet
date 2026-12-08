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
class SkillAgent:
    def __init__(self, kind, core, lib, rng): self.kind = kind; self.core = core; self.lib = lib; self.rng = rng; self.count = collections.Counter(); self.edges = collections.defaultdict(collections.Counter); self.err = collections.defaultdict(list)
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
        if not cand: return self.rng.choice(acts), None
        cand.sort(key=lambda t: (t[0], t[1]), reverse=True); _, _, s, path = cand[0]
        if path: return path[0], path
        lo = low(sig)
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
    core = Core(grid, rng, limit); core.caused = state.setdefault("caused", set()); agent = None; pend = state.setdefault("pending", {}); rej = state.setdefault("rejected", set()); acq = state.setdefault("acq", []); nextp = probe_every
    ag = SkillAgent(kind, core, lib, rng) if kind in ("C", "D", "P", "Cnolib", "Crand") else None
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
            if not lib.reach.mastered and core.steps >= W0:
                while not (lib.reach.trials >= 20 and len(lib.reach.win) >= 20 and np.mean(lib.reach.win) >= 0.85) and lib.reach.trials < 300:
                    core.layout(); sh = rng.choice(shapes_present(core.o)); ok = lib.reach.run(core, sh, eps=0.2, learn=True); lib.reach.win.append(ok); lib.reach.trials += 1
                lib.reach.mastered = np.mean(lib.reach.win) >= 0.85 if len(lib.reach.win) >= 20 else False
                if lib.reach.mastered: acq.append(("REACH", core.steps)); lib.seen_shapes |= set(shapes_present(core.o))
                continue
            if not lib.reach.mastered:
                for _ in range(H_EP):
                    if core.steps - ep0 >= H_EP: break
                    core.act(rng.randrange(5))
                continue
            lib.seen_shapes |= set(shapes_present(core.o))
            # vérification en attente (un essai par épisode, depuis un début d'épisode)
            if pend:
                key = next(iter(pend)); tpl = pend[key]; ok = verify(core, lib, tpl, world); tpl["n"] += 1; tpl["ok"] += int(ok)
                if tpl["n"] >= 5:
                    del pend[key]
                    if tpl["ok"] >= 4:
                        prog, shp = prog_of(tpl["path"]); name = "K%d" % (len(lib.skills) + 1); sk = Skill(name, prog, len(shp), tpl["event"][0]); sk.verified = True
                        for i, s in enumerate(shp): sk.classes[i].add(s)
                        sk.ev_shapes.add(tpl["event"][1]); sk.world_shapes = set(shapes_present(core.o)); lib.skills[name] = sk; acq.append((name, core.steps, tpl["event"][0], len(tpl["path"])))
                    else: rej.add(key); state.setdefault("rej_n", collections.Counter())[(tpl["event"][0], tpl["event"][1])] += 1
                continue
            sig = core.sigma(); path = None
            while core.steps - ep0 < H_EP:
                acts = lib.macro_actions(shapes_present(core.o), core.o["grip"])
                if path: a = path.pop(0)
                else: a, path = ag.choose(sig, acts); path = (path[1:] if path else None)
                if not any(a == b for b in acts): path = None; a = rng.choice(acts)
                pred = ag.modal(sig, a); ev = lib.run_macro(core, a, learn=False); hist.append(a); sig2 = core.sigma()
                ag.count[(sig, a)] += 1; ag.edges[(sig, a)][sig2] += 1; ag.err[(sig, a)].append(float(pred != sig2))
                trig = [e for e in ev if (e[0] == "grip") or (e[0] == "lit" and e[2] == 1 and e[1] in core.caused) or e[0] == "open"]
                if trig and sig2 != sig:
                    e0 = trig[0]
                    if a[0] == "S" and lib.skills[a[1]].event == e0[0]:       # reproduit par une compétence existante : étendre son domaine
                        sk = lib.skills[a[1]]; sk.ev_shapes.add(e0[1])
                        for j, s_ in enumerate(a[2]): sk.classes[j].add(s_)
                    else:
                        covered = any(k.event == e0[0] for k in lib.skills.values()) or any(p["event"][0] == e0[0] for p in pend.values())
                        path_acts = shortest(ag, sig0, sig2, hist); key = tuple(path_acts)
                        if path_acts and len(path_acts) <= 4 and not covered and key not in rej: pend[key] = {"path": path_acts, "event": e0, "n": 0, "ok": 0}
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
                        sk = rng.choice(fit or sks); bl = list(lib.insts(sk, sh)); b = rng.choice(bl); lib.run_macro(core, ("S", sk.name, b))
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
def run_seed(seed, T1=6000, T2=8000, pe1=1500, pe2=500):
    res = {"seed": seed}; wseed = seed
    for kind in ("A", "B", "C", "D", "P"):
        rng = random.Random(seed * 1009 + sum(map(ord, kind))); reach = Reach(rng, optimal=(kind == "P")); reach.mastered = (kind == "P"); lib = Lib(reach); mem = Mem(); state = {}; out = {"kind": kind, "p1": [], "p2": []}
        if kind == "P":
            for nm, prog, ns, ev_ in (("P1", [("R", 0), ("G",)], 1, "grip"), ("P2", [("R", 0), ("G",), ("R", 1), ("G",)], 2, "lit")):
                sk = Skill(nm, prog, ns, ev_); sk.verified = True; sk.predef = True; lib.skills[nm] = sk
            PREDEF = lambda gr: [lib.skills[n_].world_shapes.update(gr.shape.values()) for n_ in lib.skills] + [lib.skills["P1"].classes[0].update({gr.shape["block"]}), lib.skills["P2"].classes[0].update({gr.shape["block"]}), lib.skills["P2"].classes[1].update({gr.shape["pad"]}), lib.seen_shapes.update(gr.shape.values())]
        g1 = Grid("W1", wseed); t0 = time.time()
        if kind == "P": PREDEF(g1)
        core1 = develop(kind, g1, rng, T1, lib, mem, "W1", pe1, lambda st: out["p1"].append((st, probe(kind, lib, mem, "W1", wseed, seed + st))), state)
        out["p1"].append((core1.steps, probe(kind, lib, mem, "W1", wseed, seed + 77))); out["cls1"] = classify(core1, g1); out["acq1"] = list(state.get("acq", [])); out["reach_trials"] = lib.reach.trials; out["lib1"] = {k: (s.event, s.nslots) for k, s in lib.skills.items()}
        snap = (copy.deepcopy(lib), copy.deepcopy(mem), copy.deepcopy(state)); out["secs1"] = round(time.time() - t0, 1)
        variants = [(kind, snap)]
        if kind == "C":
            nolib = copy.deepcopy(snap); r2 = Reach(random.Random(seed + 3)); r2.mastered = False; nolib = (Lib(r2), Mem(), {"caused": set()}); variants.append(("Cnolib", nolib))
            rl = Lib(Reach(random.Random(seed + 4))); rl.reach.mastered = False
            rr = random.Random(seed + 9)
            for j in range(len(snap[0].skills)):
                prog = [rr.choice([("R", 0), ("G",), ("R", 1)]) for _ in range(rr.choice([3, 4]))]; sk = Skill("X%d" % j, prog, 2, "none"); sk.verified = True; rl.skills["X%d" % j] = sk
            variants.append(("Crand", (rl, Mem(), {"caused": set()})))
        for vk, (vlib, vmem, vstate) in variants:
            rng2 = random.Random(seed * 77 + sum(map(ord, vk))); g2 = Grid("W2", wseed); p2 = []; t0 = time.time()
            if vk == "P":
                for s_ in vlib.skills.values(): s_.classes = [set() for _ in s_.classes]
                vlib.skills["P1"].classes[0].add(g2.shape["block"]); vlib.skills["P2"].classes[0].add(g2.shape["block"]); vlib.skills["P2"].classes[1].add(g2.shape["pad"]); vlib.seen_shapes.update(g2.shape.values()); [s_.world_shapes.update(g2.shape.values()) for s_ in vlib.skills.values()]
            ak = kind if vk == kind else "C"
            core2 = develop(ak, g2, rng2, T2, vlib, vmem, "W2", pe2, lambda st: p2.append((st, probe(ak, vlib, vmem, "W2", wseed, seed + 1000 + st, "lit"), probe(ak, vlib, vmem, "W2", wseed, seed + 3000 + st, "open"))), vstate)
            p2.append((core2.steps, probe(ak, vlib, vmem, "W2", wseed, seed + 2000, "lit"), probe(ak, vlib, vmem, "W2", wseed, seed + 4000, "open"))); out2 = {"p2": p2, "acq2": list(vstate.get("acq", [])), "lib2": {k: (s.event, s.nslots) for k, s in vlib.skills.items()}, "cls2": classify(core2, g2), "secs2": round(time.time() - t0, 1)}
            res[vk] = dict(out, **out2) if vk == kind else dict(kind=vk, **out2)
    return res
def job(a):
    try: return run_seed(*a)
    except Exception:
        import traceback; return {"seed": a[0], "ERR": traceback.format_exc()[-600:]}
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3]); T1 = int(sys.argv[4]) if len(sys.argv) > 4 else 6000; T2 = int(sys.argv[5]) if len(sys.argv) > 5 else 8000
    with Pool(int(os.environ.get("NP", 8))) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, [(sd, T1, T2) for sd in range(s0, s1 + 1)]): f.write(json.dumps(r, default=str) + "\n"); f.flush(); print("ok", r["seed"], "ERR" in r, flush=True)
