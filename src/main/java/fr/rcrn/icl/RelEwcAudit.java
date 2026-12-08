package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — Audit des échelles d'EWC-01 (avant le diagnostic à faibles coefficients ; PREREGISTRATION_V21_EWC02.md). Chaîne P2, graine 1 : entraîne IDENT jusqu'à maîtrise (même procédure que RelEwc), estime la Fisher (SAMPLED/SEQUENCE, 1000 exemples), puis mesure
 * les échelles : perte d'entraînement (moyenne par exemple, lot 32), norme du gradient de perte au début de REL_ID, Fisher brute (moyenne/max/somme) et normalisée (MEAN), gradient de consolidation λ·F·(θ−θ*) pour des déplacements de référence,
 * rapport des normes, effet du clipping global (norme 1) et conversion λ_normalisé → λ_brut. Conventions : perte = entropie croisée moyenne par exemple (gradient mis à l'échelle 1/lot), pénalité ½ λ F (θ−θ*)² sans division par le lot, ajoutée avant le clipping.
 */
public final class RelEwcAudit {
    public static void main(String[] a) {
        RelEwc.Run c = new RelEwc.Run(); c.cond = "E0"; c.seed = 1; RelEwc.Task[] ts = { RelEwc.task("IDENT"), RelEwc.task("REL_ID"), RelEwc.task("NONID_D1") };
        RelComp2.M m = new RelComp2.FlatM(64, 3, 128, c.seed * 7919 + 13); Random r = new Random(c.seed * 104729L + 11);
        int ex = RelEwc.stage(m, ts[0].src, Collections.singletonList(ts[0]), c.capA, c, null, null, r); System.out.printf("IDENT maîtrisée en %d exemples, acc=%.3f%n", ex, RelComp2.accEx(m, ts[0].test));
        Consolidation k = new Consolidation(m.ps).normalization(Consolidation.Norm.NONE); Map<String, double[]> raw = k.estimateFisher(RelEwc.fdata(m, RelEwc.draw(ts[0], 1000, 31)), 1000, Consolidation.Estimator.SAMPLED, Consolidation.Unit.SEQUENCE, 5);
        Set<Param> ids = Collections.newSetFromMap(new IdentityHashMap<>()); List<Param> ps = new ArrayList<>(); for (Param p : m.ps.all()) if (ids.add(p)) ps.add(p); long n = 0; double sum = 0, mx = 0; for (Param p : ps) for (double f : raw.get(p.name)) { n++; sum += f; mx = Math.max(mx, f); }
        double meanRaw = sum / n; System.out.printf("PARAMS_UNIQUES=%d  Fisher brute : moyenne=%.4g max=%.4g somme=%.4g ; normalisation MEAN = division par %.4g (coefficient de conversion λ_brut = λ_norm / %.4g)%n", n, meanRaw, mx, sum, meanRaw, meanRaw);
        // gradient de perte au début de REL_ID (modèle encore ancré sur IDENT) : 30 lots de 32
        Random q = new Random(5); double[] gn = new double[30]; double lossSum = 0; for (int t = 0; t < 30; t++) { m.ps.zeroGrad(); double bl = 0; for (int b = 0; b < 32; b++) { RelComp2.Ex e = ts[1].src.next(q); Tape.reset(); Mat l = Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target }); bl += l.scalar(); Tape.backward(l); } m.ps.scaleGrad(1.0 / 32); gn[t] = m.ps.gradNorm(); lossSum += bl / 32; }
        Arrays.sort(gn); System.out.printf("PERTE REL_ID au début (moyenne par exemple) = %.4f ; norme du gradient de perte (lot 32) médiane=%.4g [min %.4g, max %.4g] ; par paramètre (RMS) = %.3g%n", lossSum / 30, gn[15], gn[0], gn[29], gn[15] / Math.sqrt(n));
        // gradient de consolidation à des déplacements de référence : δ par paramètre d'écart-type s (bruit gaussien), λ_norm ∈ grille
        Map<String, double[]> F = new LinkedHashMap<>(); for (Param p : ps) { double[] f = raw.get(p.name).clone(); for (int i = 0; i < f.length; i++) f[i] /= meanRaw; F.put(p.name, f); }
        System.out.println("Gradient de consolidation ‖λ F δ‖ et rapport à la norme du gradient de perte, δ_i ~ N(0, s²) (s = 0,0025 ; 0,025 [≈ déplacement moyen de E0 sur B : 8,5/√118917] ; 0,1) :");
        for (double s : new double[] { 0.0025, 0.025, 0.1 }) { Random z = new Random(8); double nrm = 0, pen = 0; for (Param p : ps) { double[] f = F.get(p.name); for (int i = 0; i < p.v.length; i++) { double d = s * z.nextGaussian(); nrm += f[i] * f[i] * d * d; pen += 0.5 * f[i] * d * d; } } nrm = Math.sqrt(nrm);
            StringBuilder sb = new StringBuilder(); for (double lam : new double[] { 0.001, 0.01, 0.1, 1, 10, 100 }) sb.append(String.format("λ=%g : ‖g_cons‖=%.4g (×%.3g du gradient de perte), pénalité=%.4g ; ", lam, lam * nrm, lam * nrm / gn[15], lam * pen)); System.out.println(String.format("  s=%.4g : ", s) + sb); }
        System.out.printf("CLIPPING global (norme 1) : le gradient de perte seul a une norme %.3g (%s) ; avec consolidation de norme ≥ 1 le clipping rééchelonne la somme, réduisant la part du gradient de perte d'autant.%n", gn[15], gn[15] < 1 ? "pas de clipping" : "clippé");
        System.out.println("Convention : perte et gradient de perte = moyenne par exemple ; Fisher = moyenne par exemple de (∇ log p)² (SEQUENCE=TOKEN ici : une ligne supervisée) ; pénalité sans division par le lot ; λ des essais EWC-01 (1, 10, 100) = λ_brut " + String.format("%.3g, %.3g, %.3g", 1 / meanRaw, 10 / meanRaw, 100 / meanRaw) + " en échelle brute.");
    }
}
