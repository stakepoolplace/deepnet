package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-S2, phase de développement S2 : progression diagnostique (addendum A1, `mlcs2/ADDENDUM_A1_DEV_S2.md`). Exploratoire.
 * <p>Distingue, sur des épisodes S2 ordinaires (requête « QRY f w ANS ») et sur trois sous-tâches :
 * <ul>
 * <li>(a) récupération de l'association : exactitude S1 ; sonde linéaire de la couleur du mot interrogé (position du mot, puis position de réponse) ;</li>
 * <li>(b) identification de la transformation : sonde linéaire de la transformation (12 classes) de la fonction interrogée (position de la fonction, position de réponse) ;
 *     sous-tâche D9 (démonstrations et requête en couleurs explicites : identification + application sans récupération) ; paires contrefactuelles P1 ;</li>
 * <li>(c) application : D9 ; écart entre sondes (couleur et transformation décodables) et réponse correcte ;</li>
 * <li>(d) transmission des représentations intermédiaires : couleur récupérée décodable à la position du mot mais pas à la position de réponse ; sous-tâches D10 (démonstrations
 *     par mots → la récupération sert l'identification) et D11 (requête par mot → la récupération sert l'application) ;</li>
 * <li>(e) production de la réponse : sonde de la réponse sur la dernière couche contre la tête de sortie ; part des sorties qui sont des couleurs.</li>
 * </ul>
 * Les sondes sont des régressions softmax entraînées sur 1 600 épisodes et testées sur 400 autres (états figés) ; hasard : couleur 1/6, transformation 1/12.
 */
public final class MlcS2Diag {
    static final int NTR = 1600, NTE = 400;

    /** régression softmax standardisée (descente de gradient complète) ; renvoie l'exactitude de test. */
    static double probe(double[][] X, int[] y, int K, int ntr) { int n = X.length, d = X[0].length; double[] mu = new double[d], sd = new double[d];
        for (int i = 0; i < ntr; i++) for (int j = 0; j < d; j++) mu[j] += X[i][j] / ntr; for (int i = 0; i < ntr; i++) for (int j = 0; j < d; j++) sd[j] += (X[i][j] - mu[j]) * (X[i][j] - mu[j]) / ntr;
        for (int j = 0; j < d; j++) sd[j] = Math.sqrt(sd[j]) + 1e-6; double[][] Z = new double[n][d + 1]; for (int i = 0; i < n; i++) { for (int j = 0; j < d; j++) Z[i][j] = (X[i][j] - mu[j]) / sd[j]; Z[i][d] = 1; }
        double[][] W = new double[d + 1][K], G = new double[d + 1][K], M = new double[d + 1][K]; double lr = 0.3, l2 = 1e-3; double[] p = new double[K];
        for (int it = 0; it < 250; it++) { for (double[] g : G) Arrays.fill(g, 0);
            for (int i = 0; i < ntr; i++) { double mx = -1e18; for (int k = 0; k < K; k++) { double s = 0; for (int j = 0; j <= d; j++) s += Z[i][j] * W[j][k]; p[k] = s; mx = Math.max(mx, s); } double se = 0; for (int k = 0; k < K; k++) { p[k] = Math.exp(p[k] - mx); se += p[k]; }
                for (int k = 0; k < K; k++) { double gk = p[k] / se - (k == y[i] ? 1 : 0); if (gk == 0) continue; for (int j = 0; j <= d; j++) G[j][k] += gk * Z[i][j]; } }
            for (int j = 0; j <= d; j++) for (int k = 0; k < K; k++) { double g = G[j][k] / ntr + l2 * W[j][k]; M[j][k] = 0.9 * M[j][k] + g; W[j][k] -= lr * M[j][k]; } }
        int ok = 0; for (int i = ntr; i < n; i++) { int b = 0; double bs = -1e18; for (int k = 0; k < K; k++) { double s = 0; for (int j = 0; j <= d; j++) s += Z[i][j] * W[j][k]; if (s > bs) { bs = s; b = k; } } if (b == y[i]) ok++; } return ok / (double) (n - ntr); }

    static String f3(double x) { return Double.isNaN(x) ? "NA" : String.format(Locale.US, "%.3f", x); }

    static String diag(MlcS2 m, int upd) { long t0 = System.currentTimeMillis(); StringBuilder sb = new StringBuilder(); String tag = upd < 0 ? "fin" : String.valueOf(upd);
        sb.append("DIAG upd=").append(tag).append(" etapes");
        for (int st : new int[] { 1, 2, 9, 10, 11 }) sb.append(" ").append(st <= 2 ? "S" + st : "D" + st).append("=").append(f3(m.accStage(new MlcS2.Opt(st), 200, 900 + st)));
        double[] p1 = m.p1(100, 940); sb.append(" P1_conjoint=").append(f3(p1[2])).append('\n');
        // sondes sur S2 ordinaire (requête plate : QRY f w ANS)
        int L = m.blk.length + 1, N = NTR + NTE; double[][][] Xw = new double[L][N][], Xf = new double[L][N][], Xa = new double[L][N][]; int[] yc = new int[N], ym = new int[N], ya = new int[N]; Random r = new Random(4242); int headOk = 0, colOut = 0;
        for (int i = 0; i < N; i++) { MlcS2.Spec s = MlcS2.gen(r, new MlcS2.Opt(2)); MlcS2.Ep e = m.render(s); int pa = e.predPos[0], pw = pa - 1, pf = e.fnPos.get(0); Tape.reset(); Mat[] H = m.hiddenAll(e);
            for (int l = 0; l < L; l++) { Xw[l][i] = row(H[l], pw); Xf[l][i] = row(H[l], pf); Xa[l][i] = row(H[l], pa); }
            yc[i] = s.pc[s.qws[0]]; ym[i] = s.fm[s.chain[0]]; ya[i] = MlcS2.answerOf(s, s.qws[0]);
            if (i >= NTR) { Mat lg = m.out.forward(Ops.sliceRows(H[L - 1], pa, pa + 1)); int b = MlcS1Rep.argmax(lg, 0); if (b == e.ans[0]) headOk++; if (m.colOf.containsKey(b)) colOut++; } }
        sb.append("SONDE couleur_recuperee@mot"); for (int l = 0; l < L; l++) sb.append(" L").append(l).append("=").append(f3(probe(Xw[l], yc, 6, NTR))); sb.append('\n');
        sb.append("SONDE couleur_recuperee@reponse"); for (int l = 0; l < L; l++) sb.append(" L").append(l).append("=").append(f3(probe(Xa[l], yc, 6, NTR))); sb.append('\n');
        sb.append("SONDE transformation@fonction"); for (int l = 0; l < L; l++) sb.append(" L").append(l).append("=").append(f3(probe(Xf[l], ym, 12, NTR))); sb.append('\n');
        sb.append("SONDE transformation@reponse"); for (int l = 0; l < L; l++) sb.append(" L").append(l).append("=").append(f3(probe(Xa[l], ym, 12, NTR))); sb.append('\n');
        sb.append("SONDE effets@fonction(moyenne_sur_6_arguments_fixes)"); for (int l = 0; l < L; l++) { double acc = 0; for (int c0 = 0; c0 < MlcS2.NC; c0++) { int[] yf = new int[N]; for (int i = 0; i < N; i++) yf[i] = MlcS2.map(ym[i], c0); acc += probe(Xf[l], yf, 6, NTR) / MlcS2.NC; } sb.append(" L").append(l).append("=").append(f3(acc)); } sb.append('\n'); // addendum A4 : conséquences f(c0) lisibles, distinct de l'identité de f
        sb.append("SONDE reponse@reponse L").append(L - 1).append("=").append(f3(probe(Xa[L - 1], ya, 6, NTR))).append(" tete_sortie=").append(f3(headOk / (double) NTE)).append(" sorties_couleur=").append(f3(colOut / (double) NTE));
        sb.append(" (").append((System.currentTimeMillis() - t0) / 1000).append(" s)\n"); return sb.toString(); }
    static double[] row(Mat h, int i) { double[] x = new double[h.c]; for (int j = 0; j < h.c; j++) x[j] = h.get(i, j); return x; }

    /** références de la progression diagnostique (aucun entraînement) : copies, solveur, et mémorisation d'une combinaison fixe (table (fonction, mot) → réponse majoritaire). */
    public static void main(String[] a) { long world = a.length > 0 ? Long.parseLong(a[0]) : 0; MlcS2 w = new MlcS2(world); System.out.println("REFERENCES monde=" + world);
        for (int st : new int[] { 1, 2, 9, 10, 11, 3 }) System.out.println(w.references(new MlcS2.Opt(st), 2000, 700 + st));
        for (int st : new int[] { 2, 9, 10, 11 }) { Random r = new Random(77 + st); Map<Long, int[]> tab = new HashMap<>(); for (int i = 0; i < 20000; i++) { MlcS2.Spec s = MlcS2.gen(r, new MlcS2.Opt(st)); long k = key(w, s); tab.computeIfAbsent(k, z -> new int[MlcS2.NC])[MlcS2.answerOf(s, s.qws[0])]++; }
            int ok = 0, seen = 0, N = 2000; for (int i = 0; i < N; i++) { MlcS2.Spec s = MlcS2.gen(r, new MlcS2.Opt(st)); int[] c = tab.get(key(w, s)); if (c == null) continue; seen++; int b = 0; for (int j = 1; j < c.length; j++) if (c[j] > c[b]) b = j; if (b == MlcS2.answerOf(s, s.qws[0])) ok++; }
            System.out.println("MEMO_COMBINAISON " + (st <= 2 ? "S" + st : "D" + st) + " table(fonction, entree)→reponse : exactitude=" + f3(ok / (double) N) + " couverture=" + f3(seen / (double) N) + " (hasard 0,167)"); }
        // solveur sur les sous-tâches et formats
        int tot = 0, okS = 0; Random r = new Random(9); for (int st : new int[] { 2, 9, 10, 11 }) for (int f = 1; f <= 3; f++) for (int i = 0; i < 300; i++) { MlcS2.Opt o = new MlcS2.Opt(st); o.fmt = f; MlcS2.Spec s = MlcS2.gen(r, o); MlcS2.Ep e = w.render(s); int[] so = w.solve(e.tok); tot++; if (so != null && Arrays.equals(so, e.ans)) okS++; }
        System.out.println("SOLVEUR sous-taches D9/D10/D11 et S2, F1–F3 : " + okS + "/" + tot); }
    static long key(MlcS2 w, MlcS2.Spec s) { int f = s.fw[s.chain[0]]; int in = s.queryCol ? 100 + s.pc[s.qws[0]] : s.pw[s.qws[0]]; return f * 1000L + in; }
}
