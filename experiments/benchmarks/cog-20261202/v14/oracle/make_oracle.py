"""Writes the privileged oracle file of an env (generator side). Lines (level = index of the level, cells = generator grid cells cx cy):
A level mod cx cy   actor of a Key module          G level mod cx cy   gate (incl. inert hybrid gates)         P level acx acy gcx gcy   true pair
O level cx cy       other object (goal, decoy, tester): the oracle abstains on it.   The goal's condition (all gates open) is NOT given."""
import sys, os, truth_d
def oracle_lines(eid):
    out = []
    for li, L in enumerate(truth_d.env_truth(eid)):
        for m in L["mods"]:
            if m["type"] != "Key":
                for c in m.get("cells", []): out.append("O %d %d %d" % (li, c[0], c[1]))
                continue
            for c in m["actors"]: out.append("A %d %d %d %d" % (li, m["idx"], c[0], c[1]))
            import cogd_gen as g
            for c in truth_d.g.DGame(eid).levels[li].mods[m["idx"]].tc: out.append("G %d %d %d %d" % (li, m["idx"], c[0], c[1]))
            for a, b in m["pairs"]: out.append("P %d %d %d %d %d" % (li, a[0], a[1], b[0], b[1]))
            if m["te"] is not None: out.append("O %d %d %d" % (li, m["te"][0], m["te"][1]))
        if L["goal"] is not None: out.append("O %d %d %d" % (li, L["goal"][0], L["goal"][1]))
        for c in L["decoys"]: out.append("O %d %d %d" % (li, c[0], c[1]))
    return out
if __name__ == "__main__":
    d = os.path.dirname(os.path.abspath(__file__)); os.makedirs(d + "/files", exist_ok=True)
    for e in sys.argv[1:]: open("%s/files/%s.txt" % (d, e), "w").write("\n".join(oracle_lines(e)) + "\n")
