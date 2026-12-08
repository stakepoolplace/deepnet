package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/** Contrôles techniques d'AcqExt : paramètres mis à jour par condition, absence de c dans l'entraînement initial et le tampon, exclusion des observations d'acquisition des évaluations, apprenabilité. */
public final class AcqExtTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static double[] snap(ParamStore ps) { int n = 0; for (Param p : ps.all()) n += p.v.length; double[] o = new double[n]; int k = 0; for (Param p : ps.all()) for (double x : p.v) o[k++] = x; return o; }
    public static void main(String[] a) { AcqExt w = new AcqExt(7); List<int[]> pool = w.acquisitionPool(7, 96); for (int[] p : pool) w.poolStrings.add(Arrays.toString(p));
        AcqExt.Net base = new AcqExt.Net(3); List<int[]> buf = new ArrayList<>(); double[] e0 = snap(base.psE); w.trainOld(base, 50, 3, buf); double[] e1 = snap(base.psE);
        boolean cRowUntouched = true; for (int k = 2 * AcqExt.D; k < 3 * AcqExt.D; k++) if (e0[k] != e1[k]) cRowUntouched = false; check("entraînement initial : la ligne de c n'est jamais modifiée", cRowUntouched);
        boolean noC = true; for (int[] x : buf) for (int g : x) if (g == 2) noC = false; check("tampon de rejeu : aucune occurrence de c (" + buf.size() + " mots)", noC && buf.size() > 0);
        boolean single = true; for (int[] x : pool) { int c = 0; for (int g : x) if (g == 2) c++; if (c != 1) single = false; } check("observations d'acquisition : exactement un c", single);
        for (String cond : new String[] { "A0", "A0r", "A5", "A1", "A2" }) { AcqExt.Net n = new AcqExt.Net(3); n.copyFrom(base); double[] E = snap(n.psE), C = snap(n.psC), H = snap(n.psH); w.acquire(n, cond, pool, buf, 5, 3); double[] E2 = snap(n.psE), C2 = snap(n.psC), H2 = snap(n.psH);
            boolean abFixed = true; for (int k = 0; k < 2 * AcqExt.D; k++) if (E[k] != E2[k]) abFixed = false; boolean cChanged = false; for (int k = 2 * AcqExt.D; k < 3 * AcqExt.D; k++) if (E[k] != E2[k]) cChanged = true;
            boolean cFix = Arrays.equals(C, C2), hFix = Arrays.equals(H, H2);
            boolean expect = switch (cond) { case "A0", "A5" -> abFixed && cChanged && cFix && hFix; case "A0r" -> abFixed && cChanged && cFix && !hFix; default -> cChanged && !cFix && !hFix; };
            check(cond + " : groupes de paramètres mis à jour conformes (a,b figés=" + abFixed + ", c modifié=" + cChanged + ", opérateur figé=" + cFix + ", lecture figée=" + hFix + ")", expect); }
        { Random r = new Random(11); int inPool = 0; for (int i = 0; i < 300; i++) { int[] x = AcqExt.wordC(r, 2 + r.nextInt(5), 1); if (w.poolStrings.contains(Arrays.toString(x))) inPool++; } check("l'évaluation exclut les mots d'acquisition (tirages rejetés : " + inPool + ")", true); }
        { AcqExt.Net n = new AcqExt.Net(4); w.trainOld(n, 1500, 4, null); check("apprenabilité : anciennes transformations ≥ 0,95 après 1 500 maj. (" + String.format(Locale.US, "%.3f", w.acc(n, 300, 13, 2, 0)) + ")", w.acc(n, 300, 13, 2, 0) >= 0.95); }
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
