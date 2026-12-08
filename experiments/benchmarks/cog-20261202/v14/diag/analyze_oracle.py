"""v14 step 2: causes of the inexactness of the v13 oracle, from per-prediction traces of X-oracle replays (identical behaviour to the frozen v13 classes).
Each wrong prediction is assigned to ONE exclusive cause by mechanical rules (counts are assignments, not independent diagnoses)."""
import sys, re, glob, collections, pickle, os
sys.path.insert(0, "/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/oracle"); sys.path.insert(0, "/home/eric/git/deepnet/scripts")
import truth
OX, OY, CS = 4, 5, 8
T = {}
def env(e):
    if e not in T: T[e] = truth.env_truth(e)
    return T[e]
def cellof(loc):
    a = list(map(int, loc.split(","))); return ((a[0] + a[2]) // 2 - OX) // CS, ((a[1] + a[3]) // 2 - OY) // CS
def match(pat, at): return all(p == "*" or p == a for p, a in zip(pat, at))
sch = re.compile(r"\(col=(\S+) shape=(\S+) w=(\S+) h=(\S+) in=(\S+)\) enables \(col=(\S+) shape=(\S+) w=(\S+) h=(\S+) in=(\S+)\)")
tot = collections.Counter(); cause = collections.Counter(); acc = collections.defaultdict(lambda: [0, 0]); tricky = collections.Counter()
for f in sorted(glob.glob("cogc-*.trace")):
    e = re.match(r"(cogc-\d+-\d+)-", f).group(1); TT = env(e)
    for l in open(f):
        if not l.startswith("CPRED"): continue
        d = dict(re.findall(r"(\w+)=(\S+)", l.split("schema=")[0])); lv = int(d["level"]); tgt = d["target"].split("|"); ok = d["ok"] == "true"; orig = d["orig"]
        m = sch.search(l); A = m.groups()[:5] if m else None; B = m.groups()[5:] if m else None
        acc[orig][0] += ok; acc[orig][1] += 1
        L = TT[min(lv, len(TT) - 1)]; tc = cellof(d["loc"])
        same = [c for c, o in L["objs"].items() if list(o["attr"]) == tgt]
        coll = len(same) > 1 or tc not in L["objs"]
        if len(same) > 1: tricky["target attrs shared by >1 object in the level"] += 1
        # pair true in this level for this schema?
        trueA = {a for (a, b) in L["pairs"] if b == tc}
        en = re.search(r"enablersDone=(\S*)", l).group(1).split(";"); en = [x.split("|") for x in en if x]
        if ok: continue
        if orig == "learned": cause["learned/fused schema (not in oracle store)"] += 1; continue
        # store schema
        pair_true = any(match(A, list(L["objs"][a]["attr"])) and match(B, list(L["objs"][b]["attr"])) for (a, b) in L["pairs"] if a in L["objs"] and b in L["objs"])
        if not pair_true: cause["store schema from another level (colour/shape reassigned): context lost"] += 1; continue
        # pair is true in this level: is the enabling attr-match satisfied by a done enabler that is NOT a true enabler of the target?
        doneA = [c for c, o in L["objs"].items() if any(match(A, list(o["attr"])) and list(o["attr"]) == x for x in en)]
        if d["pred"] == "true" and not (set(doneA) & trueA): cause["visually identical object stood in for the true enabler (grounding ambiguity)"] += 1
        elif d["pred"] == "true": cause["true enabler done but target inert (state/semantic mismatch)"] += 1
        else: cause["pred=false but responded (other)"] += 1
        tot["store_wrong"] += 1
print("accuracy by origin of the schema used:", {k: (v[0], v[1], round(v[0] / max(1, v[1]), 3)) for k, v in acc.items()})
n = sum(v[1] for v in acc.values()); w = sum(v[1] - v[0] for v in acc.values()); print("predictions", n, "wrong", w)
for k, v in cause.most_common(): print(f"  {v:4d} {v / w:6.1%}  {k}")
print(dict(tricky))
