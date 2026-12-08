package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de MlcGen2 : formats, positions des paires, invariances au décalage (REL, NOPE), sensibilité ABS, caractéristiques relatives, paramètres par mode,
 *  initialisation commune, objectifs M0/M3, apprentissage, permutation, réétiquetage des mondes, bornes. */
public final class MlcGen2Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static boolean hasParam(MlcGen2 m, String prefix) { for (Param p : m.ps.all()) if (p.name.startsWith(prefix) || p.name.contains(prefix)) return true; return false; }
    static double gradNorm(MlcGen2 m, String prefix) { double s = 0; for (Param p : m.ps.all()) if (p.name.startsWith(prefix)) for (double g : p.g) s += g * g; return Math.sqrt(s); }
    public static void main(String[] a) {
        for (int f = 1; f <= 3; f++) { MlcGen2 m = new MlcGen2(f, 0, "NOPE", "M0", 1); MlcGen2.Ep e = m.draw(new Random(3), 4, 0, 0, 0, 0); int per = f == 3 ? 3 : 4; check("F" + f + " : longueur = 1 + " + per + "·np + 3 (" + e.tok.length + ")", e.tok.length == 1 + per * 4 + 3);
            boolean pairsOk = true; for (int k = 0; k < 4; k++) { int[] pr = e.pairs.get(k); int i = e.order[k]; int w = m.wordTok[e.pw[i]], c = m.colTok[e.pc[i]]; if (f == 2 ? (e.tok[pr[0]] != c || e.tok[pr[1]] != w) : (e.tok[pr[0]] != w || e.tok[pr[1]] != c)) pairsOk = false; } check("F" + f + " : positions des paires et ordre clé/valeur corrects", pairsOk);
            check("F" + f + " : réponse = valeur liée au mot interrogé", e.ans == m.colTok[e.pc[e.qi]] && e.tok[e.ansPos - 1] == m.wordTok[e.pw[e.qi]]); }
        MlcGen2 g = new MlcGen2(1, 0, "NOPE", "M0", 1); MlcGen2.Ep gp = g.draw(new Random(4), 3, 2, 1, 5, 0); check("intercalaires : longueur = 1 + np(4 + g + d) + f + 3", gp.tok.length == 1 + 3 * (4 + 2 + 1) + 5 + 3);
        for (String p : new String[] { "NOPE", "REL", "ABS" }) { MlcGen2 m = new MlcGen2(1, 0, p, "M0", 1); MlcGen2.Ep e0 = m.draw(new Random(5), 3, 0, 0, 0, 0), e1 = m.draw(new Random(5), 3, 0, 0, 20, 0); e1.offset = 20; e1 = m.render(e0.pw, e0.pc, e0.order, e0.qi, 0, 0, 0, 20);
            Tape.reset(); double h0 = m.hidden(e0).get(e0.ansPos, 0); Tape.reset(); double h1 = m.hidden(e1).get(e1.ansPos, 0); check(p + (p.equals("ABS") ? " : sensible" : " : invariant") + " au décalage de position", p.equals("ABS") ? h0 != h1 : h0 == h1);
            check(p + " : plongement de position " + (p.equals("ABS") ? "présent" : "absent") + " des paramètres", hasParam(m, "pos") == p.equals("ABS"));
            check(p + " : biais relatif " + (p.equals("REL") ? "présent" : "absent"), hasParam(m, ".theta") == p.equals("REL")); }
        double[][][] rf = MlcGen2.relFeatures(30); boolean oneHot = true; for (int i = 0; i < 30; i++) for (int j = 0; j < 30; j++) { double s = 0; for (int b = 0; b < MlcGen2.NB; b++) s += rf[b][i][j]; if (s != (j <= i ? 1 : 0)) oneHot = false; } check("caractéristiques relatives : une classe par paire causale, aucune au-delà", oneHot && rf[9][25][5] == 1 && rf[8][12][2] == 1 && rf[3][7][4] == 1);
        MlcGen2 r = new MlcGen2(1, 0, "REL", "M0", 1); r.ps.zeroGrad(); Tape.reset(); Tape.backward(r.loss(r.draw(new Random(6), 4, 0, 0, 0, 0))); check("REL : le biais relatif reçoit un gradient", gradNorm(r, "b0.at.theta") > 0);
        MlcGen2 ia = new MlcGen2(1, 0, "ABS", "M0", 7), in = new MlcGen2(1, 0, "NOPE", "M0", 7); check("initialisation commune entre modes (plongements de jetons identiques)", Arrays.equals(ia.tok.lookup(new int[] { 13 }).v, in.tok.lookup(new int[] { 13 }).v));
        MlcGen2 m0 = new MlcGen2(1, 0, "NOPE", "M0", 1), m3 = new MlcGen2(1, 0, "NOPE", "M3", 1); MlcGen2.Ep e = m0.draw(new Random(8), 4, 0, 0, 0, 0);
        m0.ps.zeroGrad(); Tape.reset(); Tape.backward(m0.loss(e)); m3.ps.zeroGrad(); Tape.reset(); Tape.backward(m3.loss(e)); check("M0 : tête auxiliaire sans gradient ; M3 : avec", gradNorm(m0, "aux") == 0 && gradNorm(m3, "aux") > 0);
        for (String p : new String[] { "REL", "NOPE" }) { MlcGen2 m = new MlcGen2(1, 0, p, "M3", 2); double l0 = 0, l1 = 0; for (int i = 0; i < 20; i++) { Tape.reset(); l0 += m.loss(m.draw(new Random(100 + i), 3, 0, 0, 0, 0)).get(0, 0); } m.train(60, 2, 1000, false); for (int i = 0; i < 20; i++) { Tape.reset(); l1 += m.loss(m.draw(new Random(100 + i), 3, 0, 0, 0, 0)).get(0, 0); } check(p + " : la perte baisse (" + String.format(Locale.US, "%.3f → %.3f", l0 / 20, l1 / 20) + ")", l1 < l0); }
        MlcGen2.Ep pe = g.draw(new Random(9), 5, 0, 0, 0, 0); int[] ord = { 4, 2, 0, 3, 1 }; MlcGen2.Ep pp = g.render(pe.pw, pe.pc, ord, pe.qi, 0, 0, 0, 0); check("permutation de l'ordre : même réponse, autres positions", pp.ans == pe.ans && !Arrays.equals(pp.tok, pe.tok));
        MlcGen2 w1 = new MlcGen2(1, 1, "NOPE", "M0", 1), w2 = new MlcGen2(1, 2, "NOPE", "M0", 1); Set<Integer> s = new HashSet<>(); for (int t : w1.wordTok) s.add(t); for (int t : w1.colTok) s.add(t); Set<Integer> s0 = new HashSet<>(); for (int i = 0; i < MlcGen2.NW; i++) s0.add(MlcS1Rep.W0 + i); for (int i = 0; i < MlcGen2.NC; i++) s0.add(MlcS1Rep.C0 + i);
        check("mondes : réétiquetage = permutation des jetons mots+couleurs, différent entre mondes", s.equals(s0) && !Arrays.equals(w1.wordTok, w2.wordTok) && !Arrays.equals(w1.wordTok, g.wordTok));
        check("évaluation hors bornes de position → NA", Double.isNaN(new MlcGen2(1, 0, "ABS", "M0", 1).acc(8, 4, 3, 20, 60, 5, 1)));
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
