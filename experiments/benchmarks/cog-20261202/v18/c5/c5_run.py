"""C5 : exécution. Usage : python3 c5_run.py <sortie.jsonl> <graine_min> <graine_max> [politiques...]. T tourne sur (col, shpr, ori) selon la graine."""
import sys, os, json, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c5lib as C
TS = ("col", "shpr", "ori")
def job(a):
    sd, pol, out = a; T = TS[sd % 3]; t0 = time.time()
    try:
        tset = C.test_set(T, sd); evs, log = C.run_policy(T, sd, pol, sd, persist=bool(int(os.environ.get('PERSIST','0')))); rec = {"seed": sd, "T": T, "policy": pol, "ndissoc": int(sum(e["_dissoc"] for e in evs)), "n": len(evs), "fallback": log["fallback"], "decisions": log["decisions"], "mine_s": round(log["mine_s"], 1), "mine_evals": log["mine_evals"], "ck": {}}
        trace = [(i, bool(e["_dissoc"])) for i, e in enumerate(evs) if e["_dissoc"]]; rec["dissoc_at"] = [i for i, _ in trace]
        for c in C.CKPT:
            rec["ck"][c] = C.evaluate(evs[:c], T, tset, sd)
            if pol == "RAND": rec["ck"][c]["B3"] = C.evaluate(C.b3_subset(evs[:c]), T, tset, sd, engines=("R0",))["R0"]
        rec["total_s"] = round(time.time() - t0, 1)
        with open(out, "a") as f: f.write(json.dumps(rec, default=str) + "\n")
        return sd, pol, "ok"
    except Exception:
        import traceback; return sd, pol, "ERR " + traceback.format_exc()[-500:]
if __name__ == "__main__":
    from multiprocessing import Pool
    out = sys.argv[1]; s0, s1 = int(sys.argv[2]), int(sys.argv[3]); pols = sys.argv[4:] or list(C.POLICIES)
    jobs = [(sd, p, out) for sd in range(s0, s1 + 1) for p in pols]
    with Pool(int(os.environ.get("NP", 8))) as pool:
        for r in pool.imap_unordered(job, jobs, chunksize=1): print(*r, flush=True)
