package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-S1 G4 : pondération APPRISE des décalages auxiliaires (PREREGISTRATION_V21_MLCS1G4.md). Même instrument, modèle et têtes que MlcS1Gen (G2 : une tête par
 * décalage k = 1…23, toutes positions) ; seule change la pondération α_k (Σ α = 1 ; contribution auxiliaire totale 0,5).
 * G4  : α = softmax(s / τ), s_k = moyenne mobile de cos(∇_tronc L_k, ∇_tronc L_réponse), mesurée toutes les 25 mises à jour sur 8 épisodes d'ENTRAÎNEMENT frais
 *       (similarité de gradients : un objectif auxiliaire est favorisé s'il pousse le tronc dans la direction qui réduit la perte de la tâche principale).
 * G4e : contrôle « facilité » : α = softmax(−L̄_k / τe) (favorise les prédictions faciles).
 * FIX:k1,k2 : contrôle causal — décalages fixés (α uniforme sur la liste, aucune mesure), p. ex. ceux sélectionnés par G4 dans une autre exécution.
 * Aucune partition d'évaluation n'est utilisée pour apprendre α.
 */
public final class MlcS1G4 {
    static final int K = MlcS1Gen.KMAX, EVERY = 25, NB = 8; static final double TAU = 0.05, TAU_E = 0.25, EMA = 0.8;
    final MlcS1Gen.G g; final String cond; final double[] s = new double[K + 1], ease = new double[K + 1], alpha = new double[K + 1];
    final boolean fixed;
    MlcS1G4(String cond, long seed) { this.cond = cond; g = new MlcS1Gen.G("G2", seed); fixed = cond.startsWith("FIX:"); Arrays.fill(alpha, 1.0 / K); alpha[0] = 0;
        if (fixed) { Arrays.fill(alpha, 0); String[] ks = cond.substring(4).split(","); for (String k : ks) alpha[Integer.parseInt(k)] = 1.0 / ks.length; } }
    void refreshAlpha() { double mx = -1e18; for (int k = 1; k <= K; k++) mx = Math.max(mx, val(k)); double z = 0; for (int k = 1; k <= K; k++) { alpha[k] = Math.exp(val(k) - mx); z += alpha[k]; } for (int k = 1; k <= K; k++) alpha[k] /= z; }
    double val(int k) { return cond.equals("G4") ? s[k] / TAU : -ease[k] / TAU_E; }

    Mat baseLoss(MlcS1Rep.Ep e, Mat h) { Mat l = Ops.crossEntropyRows(g.m.out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), new int[] { e.ans });
        List<Integer> eqPos = new ArrayList<>(), eqTgt = new ArrayList<>(); for (int i = 0; i + 1 < e.ansPos; i++) if (e.tok[i] == MlcS1Rep.EQ) { eqPos.add(i); eqTgt.add(e.tok[i + 1]); }
        return Ops.add(l, Ops.scale(Ops.crossEntropyRows(g.m.out.forward(Ops.gatherRows(h, eqPos.stream().mapToInt(i -> i).toArray())), eqTgt.stream().mapToInt(i -> i).toArray()), MlcS1Rep.W_OBS)); }
    Mat auxK(MlcS1Rep.Ep e, Mat h, int k) { int n = e.ansPos - k + 1; int[] p = new int[n], t = new int[n]; for (int j = 0; j < n; j++) { p[j] = k + j; t[j] = e.tok[j]; } g.auxTargets += n; return Ops.crossEntropyRows(g.heads[k].forward(Ops.gatherRows(h, p)), t); }
    Mat loss(MlcS1Rep.Ep e) { Mat h = g.m.hidden(e, false); Mat l = baseLoss(e, h); Mat aux = null; double z = 0; for (int k = 1; k <= K && k <= e.ansPos; k++) z += alpha[k]; if (z <= 0) return l;
        for (int k = 1; k <= K && k <= e.ansPos; k++) { if (alpha[k] == 0) continue; Mat c = Ops.scale(auxK(e, h, k), alpha[k] / z); aux = aux == null ? c : Ops.add(aux, c); } return aux == null ? l : Ops.add(l, Ops.scale(aux, MlcS1Gen.W_AUX)); }
    boolean trunk(Param p) { return !(p.name.startsWith("auxk") || p.name.startsWith("out") || p.name.startsWith("aux.")); }
    double[] trunkGrad() { int n = 0; for (Param p : g.m.ps.all()) if (trunk(p)) n += p.g.length; double[] v = new double[n]; int i = 0; for (Param p : g.m.ps.all()) if (trunk(p)) { System.arraycopy(p.g, 0, v, i, p.g.length); i += p.g.length; } return v; }
    static double cos(double[] a, double[] b) { double d = 0, x = 0, y = 0; for (int i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / Math.sqrt(x * y + 1e-30); }
    /** mesure de similarité des gradients (et de la facilité) sur NB épisodes d'entraînement frais ; ne modifie pas les poids. */
    void measure(Random r) { if (fixed) return; long at = g.auxTargets; List<MlcS1Rep.Ep> eps = new ArrayList<>(); for (int i = 0; i < NB; i++) eps.add(MlcS1Rep.draw(r, 2 + r.nextInt(4), "M0"));
        g.m.ps.zeroGrad(); for (MlcS1Rep.Ep e : eps) { Tape.reset(); Mat h = g.m.hidden(e, false); Tape.backward(Ops.crossEntropyRows(g.m.out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), new int[] { e.ans })); } double[] gm = trunkGrad();
        for (int k = 1; k <= K; k++) { g.m.ps.zeroGrad(); double lk = 0; int n = 0; for (MlcS1Rep.Ep e : eps) { if (k > e.ansPos) continue; Tape.reset(); Mat h = g.m.hidden(e, false); Mat c = auxK(e, h, k); lk += c.get(0, 0); n++; Tape.backward(c); } if (n == 0) continue;
            double sim = cos(trunkGrad(), gm); s[k] = EMA * s[k] + (1 - EMA) * sim; ease[k] = EMA * ease[k] + (1 - EMA) * (lk / n); }
        g.m.ps.zeroGrad(); g.auxTargets = at; refreshAlpha(); }
    String alphaStr() { Integer[] idx = new Integer[K]; for (int k = 0; k < K; k++) idx[k] = k + 1; Arrays.sort(idx, (a, b) -> Double.compare(alpha[b], alpha[a])); StringBuilder sb = new StringBuilder("alpha1=" + f3(alpha[1]) + " alpha2=" + f3(alpha[2]) + " top="); for (int i = 0; i < 4; i++) sb.append(idx[i]).append(":").append(f3(alpha[idx[i]])).append(i < 3 ? "," : ""); return sb.toString(); }
    static double pearson(double[] a, double[] b) { int n = a.length - 1; double ma = 0, mb = 0; for (int k = 1; k <= n; k++) { ma += a[k]; mb += b[k]; } ma /= n; mb /= n; double c = 0, va = 0, vb = 0; for (int k = 1; k <= n; k++) { c += (a[k] - ma) * (b[k] - mb); va += (a[k] - ma) * (a[k] - ma); vb += (b[k] - mb) * (b[k] - mb); } return c / Math.sqrt(va * vb + 1e-30); }
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    public static void main(String[] a) { String cond = a[0]; long seed = Long.parseLong(a[1]); int upd = Integer.parseInt(a[2]); int every = a.length > 3 ? Integer.parseInt(a[3]) : 250;
        MlcS1G4 x = new MlcS1G4(cond, seed); MlcS1Gen.G g = x.g; Random r = new Random(seed * 104729L + 9), rm = new Random(seed * 53 + 29); long t0 = System.currentTimeMillis(), tokens = 0, measureSteps = 0; int first = -1, stable = -1, streak = 0;
        System.out.println("MLCS1G4 cond=" + cond + " seed=" + seed + " upd=" + upd + " tau=" + (cond.equals("G4") ? TAU : TAU_E) + " mesure_toutes=" + EVERY + " episodes_mesure=" + NB + " params=" + g.m.ps.count());
        for (int st = 0; st < upd; st++) { if (st % EVERY == 0) { x.measure(rm); measureSteps++; }
            g.m.ps.zeroGrad(); for (int b = 0; b < 32; b++) { MlcS1Rep.Ep e = MlcS1Rep.draw(r, 2 + r.nextInt(4), "M0"); tokens += e.tok.length; Tape.reset(); Tape.backward(x.loss(e)); } g.m.ps.scaleGrad(1.0 / 32); g.m.ps.clipGlobalNorm(1.0); g.m.ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0));
            if ((st + 1) % every == 0) { double[] acc = new double[6]; for (int np = 3; np <= 5; np++) acc[np] = MlcS1Rep.acc(g.m, np, 200, 100 + np, "single"); boolean ok = acc[3] >= 0.95 && acc[4] >= 0.95 && acc[5] >= 0.95; if (ok) { if (first < 0) first = st + 1; streak++; if (streak == 2 && stable < 0) stable = st + 1 - every; } else streak = 0;
                System.out.println("ACC upd=" + (st + 1) + " np3=" + f3(acc[3]) + " np4=" + f3(acc[4]) + " np5=" + f3(acc[5]) + " " + x.alphaStr() + " sim1=" + f3(x.s[1]) + " sim2=" + f3(x.s[2]) + " secs=" + (System.currentTimeMillis() - t0) / 1000); } }
        StringBuilder sb = new StringBuilder("ACC_FINAL"); for (int np = 1; np <= 7; np++) sb.append(" np").append(np).append("=").append(f3(MlcS1Rep.acc(g.m, np, 300, 100 + np, "single"))); System.out.println(sb);
        System.out.println("MAITRISE premiere=" + first + " stable(2 evaluations consecutives)=" + stable);
        double[] negEase = new double[K + 1]; for (int k = 1; k <= K; k++) negEase[k] = -x.ease[k]; StringBuilder al = new StringBuilder("ALPHA_FINAL"); for (int k = 1; k <= K; k++) al.append(" ").append(k).append(":").append(f3(x.alpha[k])); System.out.println(al);
        StringBuilder si = new StringBuilder("SIMILARITE_FINALE"); for (int k = 1; k <= K; k++) si.append(" ").append(k).append(":").append(f3(x.s[k])); System.out.println(si);
        StringBuilder ea = new StringBuilder("PERTE_AUX_FINALE"); for (int k = 1; k <= K; k++) ea.append(" ").append(k).append(":").append(f3(x.ease[k])); System.out.println(ea);
        System.out.println("CORRELATION alpha~facilite(-perte)=" + f3(pearson(x.alpha, negEase)) + " alpha~similarite=" + f3(pearson(x.alpha, x.s)));
        System.out.println("COUTS mises_a_jour=" + upd + " jetons=" + tokens + " cibles_aux=" + g.auxTargets + " mesures=" + measureSteps + " passes_mesure=" + measureSteps * NB * (K + 1) + " secs_entrainement=" + (System.currentTimeMillis() - t0) / 1000);
        double[] iv = MlcS1Rep.inputInterventions(g.m, 300, 7); System.out.println("INTERVENTIONS cle_changee_suit=" + f3(iv[0]) + " liaison_interrogee_changee_suit=" + f3(iv[1]) + " autre_liaison_changee_inchange=" + f3(iv[2]) + " permutation_inchange=" + f3(iv[3]));
        StringBuilder pk = new StringBuilder("SONDE_CLE@ANS"), pv = new StringBuilder("SONDE_VALEUR@ANS"); for (int l = 0; l <= 4; l++) { pk.append(" entree_couche").append(l).append("=").append(f3(MlcS1Gen.probe(g.m, l, true, 55)[0])); pv.append(" entree_couche").append(l).append("=").append(f3(MlcS1Gen.probe(g.m, l, false, 56)[0])); } System.out.println(pk); System.out.println(pv);
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
