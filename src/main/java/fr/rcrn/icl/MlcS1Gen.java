package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-S1 « objectifs intermédiaires génériques » (PREREGISTRATION_V21_MLCS1GEN.md). Réutilise l'instrument, le modèle et les vérifications de MlcS1Rep (inchangé).
 * Bras : G0 sans objectif auxiliaire ; G1 = M3 de MlcS1Rep (deux décalages choisis par le concepteur : couleur → jeton −2, ANS → jeton −1) ; G2 tous les décalages admissibles
 * (à chaque position i, prédire le jeton i−k pour tout k = 1…i, une tête par décalage) ; G3 sous-ensemble aléatoire de 2 décalages, retiré à chaque mise à jour, toutes positions.
 * Pertes communes : réponse + 0,5 × couleurs observées à « = » (comme MlcS1Rep). Contribution auxiliaire totale normalisée à 0,5 (moyenne sur les décalages actifs de la moyenne
 * sur les positions admissibles). Cibles auxiliaires = jetons PASSÉS de l'entrée (causalement accessibles ; la réponse n'est jamais dans la séquence).
 */
public final class MlcS1Gen {
    /** plus grande position de ANS à l'entraînement (np = 5) : 1 + 4·5 + 2 = 23 ; décalages admissibles 1…23. */
    static final int KMAX = 23;
    static final double W_AUX = 0.5;
    static final class G { final MlcS1Rep.Mod m; final String cond; final Linear[] heads = new Linear[KMAX + 1]; long auxTargets = 0;
        G(String cond, long seed) { this.cond = cond; m = new MlcS1Rep.Mod(cond.equals("G1") ? "M3" : "M0", seed); Random r = new Random(seed * 977 + 3); if (cond.equals("G2") || cond.equals("G3")) for (int k = 1; k <= KMAX; k++) heads[k] = new Linear(m.ps, "auxk" + k, MlcS1Rep.D, MlcS1Rep.VOC, r); } }

    /** offsets actifs pour cette mise à jour. */
    static int[] offsets(G g, Random r, int maxLen) { if (g.cond.equals("G2")) { int[] o = new int[maxLen - 1]; for (int k = 1; k < maxLen; k++) o[k - 1] = k; return o; } if (g.cond.equals("G3")) { int a = 1 + r.nextInt(maxLen - 1), b; do b = 1 + r.nextInt(maxLen - 1); while (b == a); return new int[] { a, b }; } return new int[0]; }
    static Mat loss(G g, MlcS1Rep.Ep e, int[] offs) { if (g.cond.equals("G0") || g.cond.equals("G1")) return MlcS1Rep.loss(g.m, e);
        Mat h = g.m.hidden(e, false); Mat l = Ops.crossEntropyRows(g.m.out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), new int[] { e.ans });
        List<Integer> eqPos = new ArrayList<>(), eqTgt = new ArrayList<>(); for (int i = 0; i + 1 < e.ansPos; i++) if (e.tok[i] == MlcS1Rep.EQ) { eqPos.add(i); eqTgt.add(e.tok[i + 1]); }
        l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(g.m.out.forward(Ops.gatherRows(h, eqPos.stream().mapToInt(i -> i).toArray())), eqTgt.stream().mapToInt(i -> i).toArray()), MlcS1Rep.W_OBS));
        Mat aux = null; int nk = 0; for (int k : offs) { if (k > e.ansPos) continue; int n = e.ansPos - k + 1; int[] p = new int[n], t = new int[n]; for (int j = 0; j < n; j++) { p[j] = k + j; t[j] = e.tok[k + j - k]; if (p[j] - k < 0 || p[j] - k >= p[j]) throw new IllegalStateException("cible non causale"); }
            g.auxTargets += n; Mat c = Ops.crossEntropyRows(g.heads[k].forward(Ops.gatherRows(h, p)), t); aux = aux == null ? c : Ops.add(aux, c); nk++; }
        return aux == null ? l : Ops.add(l, Ops.scale(aux, W_AUX / nk)); }
    static long g1Targets(MlcS1Rep.Ep e) { long n = 1; for (int i = 3; i < e.ansPos; i++) if (e.tok[i] >= MlcS1Rep.C0 && e.tok[i] < MlcS1Rep.C0 + MlcS1Rep.NC) n++; return n; }

    // ---------------- sondes linéaires (ridge) à l'entrée de chaque couche, position ANS : mot interrogé (clé) et couleur correcte (valeur)
    static double[] probe(MlcS1Rep.Mod m, int layer, boolean key, long seed) { Random r = new Random(seed); int ntr = 600, nte = 300, K = key ? MlcS1Rep.NW : MlcS1Rep.NC; double[][] X = new double[ntr + nte][]; int[] y = new int[ntr + nte];
        for (int i = 0; i < ntr + nte; i++) { MlcS1Rep.Ep e = MlcS1Rep.single(r, 2 + r.nextInt(4)); Tape.reset(); m.hidden(e, true); double[][] li = layer < m.blk.length ? m.layerIn.get(layer) : null; if (li == null) { Tape.reset(); li = MlcS1Rep.toArr(m.hidden(e, false)); }
            double[] v = li[e.ansPos]; X[i] = Arrays.copyOf(v, v.length + 1); X[i][v.length] = 1; y[i] = key ? e.pw[e.qi] - MlcS1Rep.W0 : e.pc[e.qi]; }
        int d = X[0].length; double[][] A = new double[d][d]; double[][] B = new double[d][K]; for (int i = 0; i < ntr; i++) { for (int a = 0; a < d; a++) { for (int b = 0; b < d; b++) A[a][b] += X[i][a] * X[i][b]; B[a][y[i]] += X[i][a]; } } for (int a = 0; a < d; a++) A[a][a] += 1e-2 * ntr;
        double[][] W = solve(A, B); int ok = 0; for (int i = ntr; i < ntr + nte; i++) { int best = 0; double bv = -1e18; for (int c = 0; c < K; c++) { double s = 0; for (int a = 0; a < d; a++) s += X[i][a] * W[a][c]; if (s > bv) { bv = s; best = c; } } if (best == y[i]) ok++; } return new double[] { (double) ok / nte }; }
    static double[][] solve(double[][] A0, double[][] B0) { int n = A0.length, k = B0[0].length; double[][] A = new double[n][], B = new double[n][]; for (int i = 0; i < n; i++) { A[i] = A0[i].clone(); B[i] = B0[i].clone(); }
        for (int c = 0; c < n; c++) { int p = c; for (int i = c + 1; i < n; i++) if (Math.abs(A[i][c]) > Math.abs(A[p][c])) p = i; double[] t = A[c]; A[c] = A[p]; A[p] = t; t = B[c]; B[c] = B[p]; B[p] = t; for (int i = 0; i < n; i++) { if (i == c) continue; double f = A[i][c] / A[c][c]; if (f == 0) continue; for (int j = c; j < n; j++) A[i][j] -= f * A[c][j]; for (int j = 0; j < k; j++) B[i][j] -= f * B[c][j]; } }
        for (int i = 0; i < n; i++) for (int j = 0; j < k; j++) B[i][j] /= A[i][i]; return B; }

    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    public static void main(String[] a) { String cond = a[0]; long seed = Long.parseLong(a[1]); int upd = Integer.parseInt(a[2]); int every = a.length > 3 ? Integer.parseInt(a[3]) : 250;
        G g = new G(cond, seed); Random r = new Random(seed * 104729L + 9), ro = new Random(seed * 31 + 17); long t0 = System.currentTimeMillis(), tokens = 0, g1t = 0; int first = -1, stable = -1, streak = 0;
        System.out.println("MLCS1GEN cond=" + cond + " seed=" + seed + " upd=" + upd + " W_OBS=" + MlcS1Rep.W_OBS + " W_AUX_total=" + (cond.equals("G0") ? 0 : W_AUX) + " params=" + g.m.ps.count());
        for (int st = 0; st < upd; st++) { g.m.ps.zeroGrad(); int[] offs = offsets(g, ro, KMAX + 1); for (int b = 0; b < 32; b++) { MlcS1Rep.Ep e = MlcS1Rep.draw(r, 2 + r.nextInt(4), "M0"); tokens += e.tok.length; if (cond.equals("G1")) g1t += g1Targets(e); Tape.reset(); Tape.backward(loss(g, e, offs)); }
            g.m.ps.scaleGrad(1.0 / 32); g.m.ps.clipGlobalNorm(1.0); g.m.ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0));
            if ((st + 1) % every == 0) { double[] acc = new double[8]; for (int np = 3; np <= 5; np++) acc[np] = MlcS1Rep.acc(g.m, np, 200, 100 + np, "single"); boolean ok = acc[3] >= 0.95 && acc[4] >= 0.95 && acc[5] >= 0.95; if (ok) { if (first < 0) first = st + 1; streak++; if (streak == 2 && stable < 0) stable = st + 1 - every; } else streak = 0;
                System.out.println("ACC upd=" + (st + 1) + " np3=" + f3(acc[3]) + " np4=" + f3(acc[4]) + " np5=" + f3(acc[5]) + " jetons=" + tokens + " cibles_aux=" + (cond.equals("G1") ? g1t : g.auxTargets) + " secs=" + (System.currentTimeMillis() - t0) / 1000); } }
        StringBuilder sb = new StringBuilder("ACC_FINAL"); for (int np = 1; np <= 7; np++) sb.append(" np").append(np).append("=").append(f3(MlcS1Rep.acc(g.m, np, 300, 100 + np, "single"))); System.out.println(sb);
        System.out.println("MAITRISE premiere=" + first + " stable(2 evaluations consecutives)=" + stable);
        System.out.println("COUTS mises_a_jour=" + upd + " jetons=" + tokens + " cibles_aux=" + (cond.equals("G1") ? g1t : g.auxTargets) + " params=" + g.m.ps.count() + " secs_entrainement=" + (System.currentTimeMillis() - t0) / 1000);
        double[] iv = MlcS1Rep.inputInterventions(g.m, 300, 7); System.out.println("INTERVENTIONS cle_changee_suit=" + f3(iv[0]) + " liaison_interrogee_changee_suit=" + f3(iv[1]) + " autre_liaison_changee_inchange=" + f3(iv[2]) + " permutation_inchange=" + f3(iv[3]));
        double[][] pt = MlcS1Rep.patching(g.m, 200, 8); StringBuilder p0 = new StringBuilder("PATCHING position_cle"), p1 = new StringBuilder("PATCHING position_ANS"); for (int l = 0; l <= 4; l++) { p0.append(" entree_couche").append(l).append("=").append(f3(pt[0][l])); p1.append(" entree_couche").append(l).append("=").append(f3(pt[1][l])); } System.out.println(p0); System.out.println(p1);
        StringBuilder pk = new StringBuilder("SONDE_CLE@ANS"), pv = new StringBuilder("SONDE_VALEUR@ANS"); for (int l = 0; l <= 4; l++) { pk.append(" entree_couche").append(l).append("=").append(f3(probe(g.m, l, true, 55)[0])); pv.append(" entree_couche").append(l).append("=").append(f3(probe(g.m, l, false, 56)[0])); } System.out.println(pk); System.out.println(pv);
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
