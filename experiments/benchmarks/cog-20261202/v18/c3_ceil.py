"""C3 : contrôle R (plafond de représentabilité, sélection privilégiée) sur les données C3. Réutilise c2_diag.job_ceil."""
import sys, os, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3env, c2_diag
from c2_gen import EXU, DATA
if __name__ == "__main__":
    from multiprocessing import Pool
    envs = [e for e in EXU if os.path.exists(os.path.join(DATA, e + ".pkl"))]
    with Pool(8) as p, open("results-c3-ceil.jsonl", "w") as f:
        for rows in p.imap_unordered(c2_diag.job_ceil, envs, chunksize=1):
            for r in rows: f.write(json.dumps(r) + "\n")
