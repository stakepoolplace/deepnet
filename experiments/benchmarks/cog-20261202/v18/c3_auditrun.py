"""C3 : audit de génération/évaluation/élimination (c3_audit.audit) du moteur v17 sur les données C3, 3 graines."""
import sys, os, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3env, c3_audit
from c2_gen import EXU, DATA
def job(a): return c3_audit.audit(a[0], a[1])
if __name__ == "__main__":
    from multiprocessing import Pool
    envs = [e for e in EXU if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p, open("results-c3-audit.jsonl", "w") as f:
        for r in p.imap_unordered(job, [(e, s) for e in envs for s in (11, 12, 13)], chunksize=1): f.write(json.dumps(r) + "\n")
