"""Instrument de développement : réaffecte les menus « dev » du générateur aux familles de « val » (EXCH/SEQ/UNLOCK2...), de sorte que les environnements cogd-<t>-<0..5>
(graines de développement, jamais celles de la validation ni du test) instancient les mêmes mécanismes. N'ouvre aucun environnement réservé ni de validation/test."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "scripts"))
import cogd_gen as G
def patch(which="val"):
    for m in (G.DM, G.PM, G.PT, G.NM, G.LK, G.COMBO, G.SURF): m["dev"] = m[which]
