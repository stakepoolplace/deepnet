package fr.rcrn.icl;

import java.util.*;

/** V21 — CONS-UNIT2 v2 : AUDIT post hoc (complément) — les fusions nécessaires existent-elles déjà (inactives) dans la bibliothèque de base ? (revise ignore toute fusion déjà indexée, sans la réactiver). usage : Seg10Audit3 <lex> <init> */
public final class Seg10Audit3 {
    public static void main(String[] a) { long lex = Long.parseLong(a[0]), init = Long.parseLong(a[1]);
        Seg05 W = new Seg05(lex); Seg10.World V = new Seg10.World(W, lex * 11 + init, new boolean[] { true, true, true, true }); Seg10Audit A = new Seg10Audit(W, V, lex, init);
        Seg05.Model m = Seg09.restore(W, Seg09.snap(new Seg08(W).build(init, lex, 3000, 60)), init); int tot = 0, exists = 0, inactive = 0;
        for (String np : A.neededPairs(m)) { String[] ab = np.split(","); int x = Integer.parseInt(ab[0]), y = Integer.parseInt(ab[1]); int[] s = Seg10Audit.concat(m.lib.seq.get(x), m.lib.seq.get(y)); Integer id = m.lib.idx.get(Arrays.toString(s)); tot++; if (id != null) { exists++; if (!m.lib.active.get(id)) inactive++; }
            System.out.println("FUSION_NECESSAIRE_EXISTANTE lex=" + lex + " init=" + init + " type=" + (A.isC1(m.lib.seq.get(x)) && A.isC2(m.lib.seq.get(y)) ? "IDIOME" : "PAIRE_CTX") + " s=" + Arrays.toString(s).replace(" ", "") + " deja_indexee=" + (id != null) + " active=" + (id != null && m.lib.active.get(id))); }
        System.out.println("BILAN lex=" + lex + " init=" + init + " necessaires=" + tot + " deja_indexees=" + exists + " dont_inactives=" + inactive); }
}
