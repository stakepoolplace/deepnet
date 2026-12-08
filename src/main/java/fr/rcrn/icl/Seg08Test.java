package fr.rcrn.icl;

import java.util.*;

/** Contrôles techniques de Seg08 (CONS-UNIT) : reconstruction déterministe, gel exact des unités non plastiques, rejeu revérifié, détection par erreurs, tampon équilibré. */
public final class Seg08Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { long lex = 61, init = 1; Seg05 W = new Seg05(lex); Seg08 s = new Seg08(W); Seg05.Model m = s.build(init, lex, 900, 60);
        Seg05 W2 = new Seg05(lex); Seg08 s2 = new Seg08(W2); Seg05.Model m2 = s2.build(init, lex, 900, 60); check("reconstruction déterministe (mêmes unités actives, mêmes plongements)", s.x.activeSet(m).equals(s2.x.activeSet(m2)) && Arrays.equals(m.U.E.v, m2.U.E.v));
        List<Seg05.Item> buf = s.buffer(m, 3, 400, 20); Map<Integer, Integer> cnt = new HashMap<>(); for (Seg05.Item it : buf) for (int v : m.lib.parse(it.L, 0, it.L.length, null, -1)) cnt.merge(v, 1, Integer::sum); check("tampon : " + buf.size() + " items, couvre " + cnt.size() + " unités", buf.size() > 100 && cnt.size() > 10);
        Set<Integer> act = s.x.activeSet(m); Set<Integer> plastic = new HashSet<>(); int i = 0; for (int u : act) if (i++ % 2 == 0) plastic.add(u); double[] before = m.U.E.v.clone(); s.adapt(m, 20, new Random(4), 3000, null, plastic);
        boolean frozen = true, moved = false; for (int u = 0; u < m.lib.seq.size(); u++) { boolean same = true; for (int k = 0; k < Seg05.D; k++) if (m.U.E.v[u * Seg05.D + k] != before[u * Seg05.D + k]) same = false; if (!plastic.contains(u) && !same) frozen = false; if (plastic.contains(u) && !same) moved = true; } check("adaptation : unités non plastiques exactement figées, plastiques modifiées", frozen && moved);
        Set<Integer> changed = new HashSet<>(Arrays.asList(0, 1, 2)); List<Seg05.Item> v0 = s.verified(buf); int[] old = W.w.lex.effect.clone(); for (int q : changed) W.w.lex.effect[q] = (W.w.lex.effect[q] + 3) % 6; List<Seg05.Item> v1 = s.verified(buf);
        boolean noStale = true; for (Seg05.Item it : v1) if (W.exec(it.x0, it.L, it.from, it.to) != it.target) noStale = false; check("rejeu : tout valide avant (" + v0.size() + "/" + buf.size() + "), filtré après changement (" + v1.size() + "), aucun item périmé rejoué", v0.size() == buf.size() && v1.size() < buf.size() && noStale);
        Set<Integer> fl = s.detect(m, new Random(9), 150); int tp = 0, nt = 0; for (int u : s.x.activeSet(m)) if (s.x.touches(m.lib.seq.get(u), changed)) { nt++; if (fl.contains(u)) tp++; } check("détection : unités touchées repérées (" + tp + "/" + nt + "), requêtes comptées", nt > 0 && tp >= nt / 2 && s.detQueries > 0);
        System.arraycopy(old, 0, W.w.lex.effect, 0, old.length); Set<Integer> fl0 = s.detect(m, new Random(9), 150); check("détection sans changement : peu d'unités repérées (" + fl0.size() + " vs " + fl.size() + ")", fl0.size() < fl.size());
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
