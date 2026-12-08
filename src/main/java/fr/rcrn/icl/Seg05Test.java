package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de Seg05 (SEG-04) : exécuteur, interface développementale, propagation des gradients de T1 et T2, gel en phase d'expérience, variantes retenues absentes. */
public final class Seg05Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static double[] snap(ParamStore ps) { int n = 0; for (Param p : ps.all()) n += p.v.length; double[] o = new double[n]; int k = 0; for (Param p : ps.all()) for (double x : p.v) o[k++] = x; return o; }
    public static void main(String[] a) { Seg05 W = new Seg05(17); Random r = new Random(3);
        { boolean same = true; for (int i = 0; i < 2000; i++) { AbsWorld.Ex e = W.w.gen(r, 0, 1, 6); int[] L = Seg05.letters(e); if (W.exec(0, L, 0, L.length) != e.answer) same = false; } check("exécuteur : flux alignés = sémantique du générateur (2000 flux)", same); }
        { int partial = 0, n = 0; for (int[] t : W.trueWords) for (int k = 1; k < t.length; k++) { n++; if (W.exec(3, t, 0, k) == 3) partial++; } check("exécuteur : un préfixe strict de mot n'a aucun effet (" + partial + "/" + n + ")", partial == n); }
        { int held = 0; for (int i = 0; i < 20000; i++) if (W.usesHeld(W.trainable(W.w.gen(r, 0, 1, 4)))) held++; check("variantes retenues absentes des flux d'entraînement", held == 0 && W.heldWords.size() == 3); }
        // interface développementale
        { Seg05.Lib L = new Seg05.Lib(); int[] wd = W.trueWords.get(0); int u = L.add(wd, "t"); int[] s = new int[wd.length * 2]; System.arraycopy(wd, 0, s, 0, wd.length); System.arraycopy(wd, 0, s, wd.length, wd.length);
            check("découpage : mot reconnu comme une unité", Arrays.equals(L.parse(s, 0, s.length, null, -1), new int[] { u, u }));
            L.abandon(0); check("abandon : une lettre n'est jamais abandonnée (repli)", L.active.get(0)); L.abandon(u); check("abandon : l'unité n'est plus appariée", L.parse(wd, 0, wd.length, null, -1).length == wd.length); L.keep(u); check("garder : réactivation", L.parse(wd, 0, wd.length, null, -1).length == 1);
            int mg = L.merge(u, u); check("fusion : la paire devient une unité", Arrays.equals(L.parse(s, 0, s.length, null, -1), new int[] { mg }));
            int[] sp = L.split(mg, wd.length); check("subdivision : l'unité fusionnée est abandonnée, ses parties sont appariées", sp[0] == u && sp[1] == u && !L.active.get(mg) && L.parse(s, 0, s.length, null, -1).length == 2);
            L.revise(u, Set.of(-1)); int[] p = L.parse(s, 0, s.length, null, -1); check("révision du domaine : unité appariée en début de flux seulement", p[0] == u && p.length == 1 + wd.length); L.revise(u, null); }
        // gradients : T1 et T2 atteignent les plongements d'unités utilisées et l'opérateur
        { Seg05.Model m = new Seg05.Model(W, "S4", 1); for (int[] t : W.trueWords) m.lib.add(t, "p"); Seg05.Item i1 = W.t1Item(r, 2, 3), i2 = W.t2Item(m, r, 2, 3);
            for (Seg05.Item it : new Seg05.Item[] { i1, i2 }) { m.psU.zeroGrad(); m.psO.zeroGrad(); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); int[] us = m.lib.parse(it.L, it.from, it.to, null, -1); double gu = 0; for (int u : us) for (int k = 0; k < Seg05.D; k++) gu += Math.abs(m.U.E.g[u * Seg05.D + k]);
                check((it.t2 ? "T2" : "T1") + " : gradient non nul vers les plongements des unités utilisées (" + String.format(Locale.US, "%.2e", gu) + ") et vers l'opérateur", gu > 0 && m.psO.gradNorm() > 0); } }
        { Seg05.Model m = new Seg05.Model(W, "S1", 1); m.lib.add(W.trueWords.get(0), "p"); List<Seg05.Item> pool = new ArrayList<>(); for (int i = 0; i < 8; i++) pool.add(W.t1Item(r, 1, 2)); double[] o0 = snap(m.psO), u0 = snap(m.psU); W.train(m, 3, r, 0, true, pool); check("phase d'expérience : opérateur figé, plongements mis à jour", Arrays.equals(o0, snap(m.psO)) && !Arrays.equals(u0, snap(m.psU))); }
        { Seg05.Model m = new Seg05.Model(W, "S2", 1); for (int[] t : W.trueWords) m.lib.add(t, "p"); List<Seg05.Item> v = W.valSet(m, 5, 30); double[][] u = W.utilities(m, v); double nz = 0; for (int x = 0; x < m.lib.seq.size(); x++) nz += Math.abs(u[0][x]) + Math.abs(u[1][x]); check("sélection : utilités non nulles calculées par retrait et redécoupage", nz > 0); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
