"""Génération des flux C4 (neutre) : 3 flux d'entraînement (graines 11-13, 3000 bruts) + 1 flux de test (graine 99), graines salées C4, développement uniquement."""
import sys, os, pickle, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c4env, c2lib
from c2_gen import EXU, DATA
def job(e):
    try:
        t0 = time.time(); d = {"train": {s: c2lib.collect(e, 3000, s) for s in (11, 12, 13)}, "test": c2lib.collect(e, 3000, 99)}
        os.makedirs(DATA, exist_ok=True); pickle.dump(d, open(os.path.join(DATA, e + ".pkl"), "wb")); return e, round(time.time() - t0)
    except Exception as ex: return e, "ERR " + repr(ex)[:150]
if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(DATA, exist_ok=True)
    with Pool(8) as p:
        for r in p.imap_unordered(job, EXU, chunksize=1): print(*r, flush=True)
