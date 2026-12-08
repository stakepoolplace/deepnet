package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques de MlcS1G4 : α normalisé, α uniforme ≡ G2, la mesure ne modifie pas les poids, gradients de tronc non nuls, filtrage des têtes. */
public final class MlcS1G4Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static double[] snap(ParamStore ps) { int n = 0; for (Param p : ps.all()) n += p.v.length; double[] o = new double[n]; int k = 0; for (Param p : ps.all()) for (double x : p.v) o[k++] = x; return o; }
    public static void main(String[] a) { Random r = new Random(4);
        MlcS1G4 x = new MlcS1G4("G4", 1); double sum = 0; for (int k = 1; k <= MlcS1G4.K; k++) sum += x.alpha[k]; check("α initial uniforme, somme 1", Math.abs(sum - 1) < 1e-12);
        MlcS1Rep.Ep e = MlcS1Rep.single(r, 4); Tape.reset(); double l4 = x.loss(e).get(0, 0); MlcS1Gen.G g2 = new MlcS1Gen.G("G2", 1); Tape.reset(); double l2 = MlcS1Gen.loss(g2, e, MlcS1Gen.offsets(g2, r, MlcS1Gen.KMAX + 1)).get(0, 0); check("α uniforme : perte identique à G2 (" + l4 + " vs " + l2 + ")", Math.abs(l4 - l2) < 1e-9);
        double[] before = snap(x.g.m.ps); x.measure(new Random(9)); check("la mesure ne modifie pas les poids", Arrays.equals(before, snap(x.g.m.ps)));
        sum = 0; for (int k = 1; k <= MlcS1G4.K; k++) sum += x.alpha[k]; check("α après mesure : somme 1 (" + sum + ")", Math.abs(sum - 1) < 1e-9);
        boolean nz = false; for (int k = 1; k <= MlcS1G4.K; k++) if (x.s[k] != 0) nz = true; check("similarités de gradient calculées (non nulles)", nz);
        int heads = 0, trunk = 0; for (Param p : x.g.m.ps.all()) { if (x.trunk(p)) trunk++; else heads++; } check("tronc / têtes séparés (" + trunk + " tenseurs de tronc, " + heads + " de têtes)", trunk > 0 && heads >= MlcS1G4.K + 1);
        MlcS1G4 y = new MlcS1G4("G4e", 1); y.measure(new Random(9)); int best = 1; for (int k = 2; k <= MlcS1G4.K; k++) if (y.alpha[k] > y.alpha[best]) best = k; int easiest = 1; for (int k = 2; k <= MlcS1G4.K; k++) if (y.ease[k] < y.ease[easiest]) easiest = k; check("G4e : le poids maximal va au décalage de plus faible perte", best == easiest);
        long at = x.g.auxTargets; x.measure(new Random(3)); check("la mesure ne compte pas de cibles auxiliaires d'entraînement", x.g.auxTargets == at);
        MlcS1G4 f = new MlcS1G4("FIX:1,2", 1); check("FIX : α = 0,5 sur 1 et 2, 0 ailleurs", f.alpha[1] == 0.5 && f.alpha[2] == 0.5 && f.alpha[3] == 0); f.measure(new Random(1)); check("FIX : la mesure ne change pas α", f.alpha[1] == 0.5 && f.alpha[5] == 0);
        MlcS1Gen.G g3 = new MlcS1Gen.G("G3", 1); MlcS1Rep.Ep e2 = MlcS1Rep.single(new Random(8), 5); Tape.reset(); double lf = f.loss(e2).get(0, 0); Tape.reset(); double lg = MlcS1Gen.loss(g3, e2, new int[] { 1, 2 }).get(0, 0); check("FIX:1,2 ≡ G3 avec décalages {1,2} (" + lf + " vs " + lg + ")", Math.abs(lf - lg) < 1e-9);
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
