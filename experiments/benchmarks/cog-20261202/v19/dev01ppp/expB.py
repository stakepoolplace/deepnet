"""DEV-01″ Expérience B : réutilisation à partir de développements identiques. Usage : python3 expB.py <sortie.jsonl> <graine_min> <graine_max>"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dev_run as R
from expA import VARS
def job(seed):
    try:
        r0 = R.run_seed2(seed, 8000, 8000, 500, w1flags={}, variants=("A1", "C1", "B1", "Rand", "P"))
        r1 = R.run_seed2(seed, 8000, 8000, 500, w1flags=VARS["Vcp"], variants=("C1",))
        r0["C1cp"] = r1["C1"]; r0["avail_cp"] = r1["avail"]; r0["acq1_cp"] = r1["acq1"]; r0["p1_cp"] = r1["p1"]; return r0
    except Exception:
        import traceback; return {"seed": seed, "ERR": traceback.format_exc()[-600:]}
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3])
    with Pool(int(os.environ.get("NP", 8))) as p, open(out, "a") as f:
        for r in p.imap_unordered(job, range(s0, s1 + 1)): f.write(json.dumps(r, default=str) + "\n"); f.flush(); print("ok", r["seed"], "ERR" in r, flush=True)
