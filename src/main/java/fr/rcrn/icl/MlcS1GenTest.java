package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de MlcS1Gen : causalité, cibles auxiliaires passées, aucune fuite de la réponse, normalisation, gradients par bras. */
public final class MlcS1GenTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { Random r = new Random(5);
        { MlcS1Gen.G g = new MlcS1Gen.G("G2", 1); boolean causal = true; for (int t = 0; t < 20; t++) { MlcS1Rep.Ep e = MlcS1Rep.single(r, 4); int i = 2 + r.nextInt(e.ansPos - 2); MlcS1Rep.Ep f = new MlcS1Rep.Ep(); f.tok = e.tok.clone(); f.ansPos = e.ansPos; for (int j = i + 1; j < f.tok.length; j++) f.tok[j] = MlcS1Rep.W0 + r.nextInt(MlcS1Rep.NW);
                Tape.reset(); double[][] h1 = MlcS1Rep.toArr(g.m.hidden(e, false)); Tape.reset(); double[][] h2 = MlcS1Rep.toArr(g.m.hidden(f, false)); for (int p = 0; p <= i; p++) for (int k = 0; k < h1[p].length; k++) if (Math.abs(h1[p][k] - h2[p][k]) > 1e-12) causal = false; } check("états cachés aux positions ≤ i indépendants des jetons > i", causal); }
        { boolean inSeq = false; for (int t = 0; t < 500; t++) { MlcS1Rep.Ep e = MlcS1Rep.single(r, 2 + r.nextInt(4)); for (int j = e.ansPos + 1; j < e.tok.length; j++) inSeq = true; } check("la réponse n'est jamais présente après ANS (séquence terminée à ANS)", !inSeq); }
        { int[] o2 = MlcS1Gen.offsets(new MlcS1Gen.G("G2", 1), r, MlcS1Gen.KMAX + 1); boolean all = o2.length == MlcS1Gen.KMAX; for (int k = 0; k < o2.length; k++) if (o2[k] != k + 1) all = false; check("G2 : décalages 1…" + MlcS1Gen.KMAX, all);
            boolean distinct = true; int[] c = new int[MlcS1Gen.KMAX + 1]; MlcS1Gen.G g3 = new MlcS1Gen.G("G3", 1); for (int t = 0; t < 4000; t++) { int[] o3 = MlcS1Gen.offsets(g3, r, MlcS1Gen.KMAX + 1); if (o3.length != 2 || o3[0] == o3[1]) distinct = false; for (int k : o3) c[k]++; } int mn = Integer.MAX_VALUE, mx = 0; for (int k = 1; k <= MlcS1Gen.KMAX; k++) { mn = Math.min(mn, c[k]); mx = Math.max(mx, c[k]); } check("G3 : 2 décalages distincts, couverture uniforme 1…" + MlcS1Gen.KMAX + " (min " + mn + ", max " + mx + ")", distinct && mn > 0.6 * mx); }
        // normalisation : la perte auxiliaire de G2 vaut 0,5 × moyenne des pertes par décalage ; vérifiée en annulant les têtes (logits nuls → CE = ln 28)
        { MlcS1Gen.G g = new MlcS1Gen.G("G2", 1); for (int k = 1; k <= MlcS1Gen.KMAX; k++) for (Param p : List.of(g.heads[k].W, g.heads[k].b)) Arrays.fill(p.v, 0); MlcS1Rep.Ep e = MlcS1Rep.single(r, 3); Tape.reset(); double full = MlcS1Gen.loss(g, e, MlcS1Gen.offsets(g, r, MlcS1Gen.KMAX + 1)).get(0, 0); Tape.reset(); double base = MlcS1Gen.loss(new MlcS1Gen.G("G0", 1), e, new int[0]).get(0, 0);
            MlcS1Gen.G g0 = new MlcS1Gen.G("G2", 1); for (int k = 1; k <= MlcS1Gen.KMAX; k++) for (Param p : List.of(g0.heads[k].W, g0.heads[k].b)) Arrays.fill(p.v, 0); Tape.reset(); double noAux = MlcS1Gen.loss(g0, e, new int[] { 99 }).get(0, 0);
            check("G2 : contribution auxiliaire = 0,5 × ln 28 quand les têtes sont nulles (" + String.format(Locale.US, "%.4f", full - noAux) + ")", Math.abs((full - noAux) - 0.5 * Math.log(28)) < 1e-9); }
        for (String c : new String[] { "G0", "G1", "G2", "G3" }) { MlcS1Gen.G g = new MlcS1Gen.G(c, 1); g.m.ps.zeroGrad(); MlcS1Rep.Ep e = MlcS1Rep.single(r, 3); Tape.reset(); Tape.backward(MlcS1Gen.loss(g, e, MlcS1Gen.offsets(g, r, MlcS1Gen.KMAX + 1))); check(c + " : gradient non nul vers le tronc", g.m.ps.gradNorm() > 0); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
