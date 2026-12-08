"""Génération des flux d'événements C2 (neutre : aucune analyse de résultat). Un fichier par environnement."""
import sys, os, pickle, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2lib
DATA = os.environ.get("C2DATA", "/tmp/claude-1000/-home-eric-git-deepnet/b781b065-12bf-4e43-bb5b-5deea3224a16/scratchpad/c2data")
EXU = ["%02d-%d" % (t, i) for t in (1, 2, 4, 6, 8, 12, 16) for i in (0, 2, 3, 5)]
SEQ = ["%02d-%d" % (t, i) for t in (1, 2, 6, 8, 12) for i in (1, 4)]
def job(e):
    try:
        t0 = time.time(); d = {"train": {s: c2lib.collect(e, 3000, s) for s in (11, 12, 13)}, "o1": c2lib.collect(e, 5000, 14), "test": c2lib.collect(e, 3000, 99), "test_random": c2lib.collect(e, 1500, 98, mode="random")}
        pickle.dump(d, open(os.path.join(DATA, e + ".pkl"), "wb")); return e, round(time.time() - t0)
    except Exception as ex: return e, "ERR " + repr(ex)[:150]
if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(8) as p:
        for r in p.imap_unordered(job, EXU + SEQ, chunksize=1): print(*r, flush=True)
