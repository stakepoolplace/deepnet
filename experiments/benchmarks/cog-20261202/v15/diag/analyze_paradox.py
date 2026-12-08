"""v15 §3-5: the 96 % paradox. Input: 48 traced replays of X00 (16 cogd Key envs x seeds 1-3; behaviour identical to the frozen v13-x without epistemic hook). Counts are assignments, runs are the
unit of independence (per-run values, bootstrap over runs); thousands of repeated predictions are NOT treated as independent observations."""
import re, glob, collections, json, statistics, random, sys
sys.path.insert(0, "/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v14/oracle")
OX, OY, CS = 4, 5, 8
def cellid(loc):
    a = list(map(int, loc.split(","))); cx = ((a[0] + a[2]) // 2 - OX) // CS; cy = ((a[1] + a[3]) // 2 - OY) // CS
    return cx * 8 + cy if 0 <= cx < 7 and 0 <= cy < 6 and a[0] >= OX and a[1] >= OY and a[3] < OY + 6 * CS else -1
def role_tables(env):
    T = {}
    for l in open("/home/eric/git/deepnet/experiments/benchmarks/cog-20261202/v14/oracle/files/%s.txt" % env):
        p = l.split()
        if p[0] in "AGO": T.setdefault(int(p[1]), {})[int(p[-2]) * 8 + int(p[-1])] = p[0]
    return T
res = {(r["game"], r["seed"]): r for r in map(json.loads, open("results.jsonl"))}
runs = {}
for f in sorted(glob.glob("cogd-*.trace")):
    env, seed = re.match(r"(cogd-\d+-\d+)-(\d+)", f).groups(); seed = int(seed); T = role_tables(env)
    P = collections.Counter(); pl = []; cp = []; lives = []
    for l in open(f):
        if l.startswith("PLAN"):
            d = dict(re.findall(r"(\w+)=(\S+)", re.sub(r"concept=\[.*?\] ", "", l))); cells = d["cells"].split(">"); ca, cb = int(cells[0]), int(cells[1])
            sc = re.search(r"concept=\[(.*?)\] conf", l).group(1); wild = sc.count("=*") 
            pl.append(dict(d, ca=ca, cb=cb, wild=wild, sc=sc, role_a=T.get(int(d["level"]), {}).get(ca, "-" if ca < 0 else "?"), role_b=T.get(int(d["level"]), {}).get(cb, "-" if cb < 0 else "?")))
        elif l.startswith("LIFE"): lives.append(dict(re.findall(r"(\w+)=(\S+)", l)))
        elif l.startswith("CPRED"):
            d = dict(re.findall(r"(\w+)=(\S+)", l.split("schema=")[0])); c = cellid(d["loc"]); lv = int(d["level"]); cp.append(dict(d, role=T.get(lv, {}).get(c, "-" if c < 0 else "?")))
    runs[(env, seed)] = dict(plans=pl, preds=cp, lives=lives, res=res[(env, seed)])
print("runs", len(runs), "solved all levels", sum(r["res"]["levels"] == r["res"]["winLevels"] for r in runs.values()))
# ---- 1. predictions
allp = [p for r in runs.values() for p in r["preds"]]; n = len(allp); ok = sum(p["ok"] == "true" for p in allp)
print("\n[1] predictions", n, "ok", ok, round(ok / n, 4))
by = collections.Counter(); 
for p in allp: by[(p["pred"], p["actual"], p["role"])] += 1
print(" (pred,actual,role) counts:"); [print("   ", k, v) for k, v in sorted(by.items(), key=lambda x: -x[1])[:14]]
pos = [p for p in allp if p["pred"] == "true"]; neg = [p for p in allp if p["pred"] == "false"]
print(" positives", len(pos), "precision", round(sum(p["ok"] == "true" for p in pos) / max(1, len(pos)), 3), "| negatives", len(neg), "precision", round(sum(p["ok"] == "true" for p in neg) / max(1, len(neg)), 3))
for ro in ("A", "G", "O", "-", "?"):
    q = [p for p in allp if p["role"] == ro]; print("  role", ro, len(q), "acc", round(sum(p["ok"] == "true" for p in q) / max(1, len(q)), 3))
# repetition: same target loc in same level/life... predictions per distinct (run, level, loc)
dist = set((k, p["level"], p["loc"]) for k, r in runs.items() for p in r["preds"]); print(" distinct (run,level,object):", len(dist), "mean repeats", round(n / len(dist), 1))
# per-run accuracy distribution
pr = [sum(p["ok"] == "true" for p in r["preds"]) / len(r["preds"]) for r in runs.values() if r["preds"]]; print(" per-run accuracy: mean", round(statistics.mean(pr), 3), "min", round(min(pr), 3), "median", round(statistics.median(pr), 3))
# ---- 2. plans
allpl = [p for r in runs.values() for p in r["plans"]]; N = len(allpl); print("\n[2] plans", N)
print(" observed:", dict(collections.Counter(p["observed"] for p in allpl)), "| penalty plans", sum(p["penalty"] == "true" for p in allpl))
print(" untracked (a or b outside the grid area / unknown):", sum(p["ca"] < 0 or p["cb"] < 0 for p in allpl))
rr = collections.Counter((p["role_a"], p["role_b"]) for p in allpl); print(" (role A, role B) of plans:", dict(rr.most_common(8)))
ex = [p for p in allpl if p["observed"] in ("opened", "closed")]; op = sum(p["observed"] == "opened" for p in ex); print(" executed plans", len(ex), "opened", op, "-> conditional success", round(op / max(1, len(ex)), 3))
print(" plans with fully wild enabler (A = '* * * *'):", sum(p["wild"] >= 4 and p["sc"].split(" enables")[0].count("=*") >= 4 for p in allpl))
print(" by spec of schema (number of '*' overall):", dict(sorted(collections.Counter(p["wild"] for p in allpl).items())))
tp = [p for p in allpl if p["role_a"] == "A" and p["role_b"] == "G"]; print(" plans actor->gate :", len(tp), "opened", sum(p["observed"] == "opened" for p in tp))
# ---- 3. repetition and lives
rep = sum(int(p["priorTries"]) > 0 for p in allpl); repf = sum(int(p["priorFails"]) > 0 for p in allpl)
print("\n[3] plans repeating an earlier attempted pair (same level, cells):", rep, "after an earlier failure:", repf, round(repf / N, 3))
for k in ("penalty",): pass
lv = [l for r in runs.values() for l in r["lives"]]; lost = [l for l in lv if l["reason"] == "GAME_OVER"]
print(" lives", len(lv), "lost", len(lost), "lost with >=1 plan:", sum(int(l["plans"]) > 0 for l in lost), "lost with penalised plan:", sum(int(l["penaltyPlans"]) > 0 for l in lost), "clicks in lost lives", sum(int(l["clicks"]) for l in lost), "of actions", sum(r["res"]["actionsUsed"] for r in runs.values()))
rs = [(r["res"]["actionsUsed"], sum(1 for l in r["lives"] if l["reason"] == "GAME_OVER" and int(l["penaltyPlans"]) > 0), len(r["plans"]), sum(p["observed"] == "opened" for p in r["plans"])) for r in runs.values()]
# ---- 4. per-concept errors
con = collections.defaultdict(lambda: [0, 0, 0]); 
for p in allpl: c = con[p["sc"]]; c[0] += 1; c[1] += p["observed"] == "opened"; c[2] += p["penalty"] == "true"
top = sorted(con.items(), key=lambda x: -x[1][0])[:5]; print("\n[4] distinct concepts used in plans:", len(con), "; share of plans by the 5 most used:", round(sum(v[0] for _, v in top) / N, 3)); [print("   ", v, k[:150]) for k, v in top]
print(" concepts with >=20 plans and zero success:", sum(1 for v in con.values() if v[0] >= 20 and v[1] == 0), "of", sum(1 for v in con.values() if v[0] >= 20))
# confidence revision after failure
fa = [p for p in allpl if p["observed"] == "closed"]; print(" failed plans whose schema was dropped right after:", sum(p["alive"] == "false" for p in fa), "of", len(fa), "; confidence (fail count) increased:", sum(1 for p in fa if p["confAfter"].split("/")[1] != p["conf"].split("/")[1]))
# per-env outcome
pe = collections.defaultdict(lambda: [0, 0, 0, 0]); 
for (e, s), r in runs.items(): x = pe[e.split("-")[1]]; x[0] += len(r["plans"]); x[1] += sum(p["observed"] == "opened" for p in r["plans"]); x[2] += r["res"]["levels"]; x[3] += r["res"]["winLevels"]
print("\n[5] per task (plans, opened, levels solved/available):", {t: tuple(v) for t, v in sorted(pe.items())})
