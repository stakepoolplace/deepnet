"""DIAGNOSTIC ONLY (docs/ARC3_V13_PREREGISTRATION_2026-12-02.md): builds, from the generator's ground truth, the exact enabler->enabled schemas of every level of the
all-KEY validation environments, in the ConceptMemory store format. Never used by an agent run outside the oracle conditions."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, "/home/eric/git/deepnet/scripts")
import truth
out = os.path.dirname(os.path.abspath(__file__)); envs = []
for t in range(1, 17):
    for i in (6, 7, 8):
        eid = "cogc-%02d-%d" % (t, i)
        try: T = truth.env_truth(eid)
        except Exception as e: print("skip", eid, e); continue
        if not all(set(l["mods"]) <= {"CKey", "CGoalClick"} for l in T): continue
        lines = set()
        for l in T:
            for (a, b) in l["pairs"]:
                if a in l["objs"] and b in l["objs"]: lines.add("|".join(l["objs"][a]["attr"]) + ">" + "|".join(l["objs"][b]["attr"]) + ">20>0")
        open(os.path.join(out, "store-%s.txt" % eid), "w").write("\n".join(sorted(lines)) + "\n"); envs.append((eid, len(lines)))
json.dump(envs, open(os.path.join(out, "envs.json"), "w")); print(len(envs), "all-KEY envs", envs[:6])
