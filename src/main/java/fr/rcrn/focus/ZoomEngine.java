package fr.rcrn.focus;

import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Moteur de zoom attentionnel, générique. Il n'utilise que : les embeddings, la structure typée du graphe, un vecteur de CONTRÔLE
 * (objectif, tâche, résultats antérieurs…) et des paramètres appris. Aucun nom de concept, aucun domaine, aucune condition.
 *
 * Une focale est une distribution f sur les nœuds. Un réglage de zoom (v2) = (mus, w) :
 *   mus = pour CHAQUE saut t, un mélange (reste, monter, descendre, latéral) -> DIRECTION de déplacement (parcours non stationnaire) ;
 *   w   = profil de résolution sur les longueurs de marche m (softmax de logits appris) -> ÉTENDUE (continue, non discrète).
 * Proximité structurelle : rho = sum_m w_m f P_1 ... P_m, avec P_t = mu_t0 I + mu_t1 U + mu_t2 D + mu_t3 L. P_t est une marche aléatoire : elle est
 * définie pour n'importe quel graphe (plusieurs parents, relations transversales, cycles) et reste bornée (sous-stochastique).
 * Les opérateurs U/D/L sont des sommes de matrices par type de relation pondérées par des portes APPRISES sigmoid(g_r).
 */
public final class ZoomEngine {
    public static final int DIRECTIONS = 4;      // reste, monter, descendre, latéral
    public final int d, hops;
    private final Param gateUp, gateDown, gateLat;
    private final Mlp policy;

    /** Réglage : un mélange de directions PAR SAUT (mus[t-1], t = 1..hops ; chacun [1 x 4]) et un profil de résolution w [1 x (hops+1)] sur les sauts. */
    public record Setting(Mat[] mus, Mat w) { }

    public ZoomEngine(ParamStore ps, String name, int d, int hidden, int relationTypes, int hops, Random rnd) {
        this.d = d;
        this.hops = hops;
        gateUp = ps.add(Param.constant(name + ".gateUp", 1, relationTypes, 2.0));
        gateDown = ps.add(Param.constant(name + ".gateDown", 1, relationTypes, 2.0));
        gateLat = ps.add(Param.constant(name + ".gateLat", 1, relationTypes, 2.0));
        policy = new Mlp(ps, name + ".policy", d, hidden, hops * DIRECTIONS + hops + 1, rnd);
    }

    /** Politique de zoom apprise : contrôle [1 x d] -> directions par saut + profil de résolution. */
    public Setting setting(Mat control) {
        Mat out = policy.forward(control);
        Mat[] mus = new Mat[hops];
        for (int t = 0; t < hops; t++) mus[t] = Ops.softmaxRows(Ops.sliceCols(out, t * DIRECTIONS, (t + 1) * DIRECTIONS));
        Mat w = Ops.softmaxRows(Ops.sliceCols(out, hops * DIRECTIONS, hops * DIRECTIONS + hops + 1));
        return new Setting(mus, w);
    }

    /** Réglage explicite stationnaire (profil v1 : poids des sauts softmax(-lambda m)). */
    public static Setting fixed(double stay, double up, double down, double lateral, double lambda) {
        return fixed(stay, up, down, lateral, lambda, 12);
    }

    public static Setting fixed(double stay, double up, double down, double lateral, double lambda, int hops) {
        double s = stay + up + down + lateral;
        Mat[] mus = new Mat[hops];
        for (int t = 0; t < hops; t++) mus[t] = Mat.row(stay / s, up / s, down / s, lateral / s);
        Mat w = new Mat(1, hops + 1);
        double z = 0;
        for (int m = 0; m <= hops; m++) { w.v[m] = Math.exp(-lambda * m); z += w.v[m]; }
        for (int m = 0; m <= hops; m++) w.v[m] /= z;
        return new Setting(mus, w);
    }

    /** Réglage explicite à parcours donné : directions par saut et profil de résolution. */
    public static Setting path(double[][] mus, double[] w) {
        Mat[] ms = new Mat[mus.length];
        for (int t = 0; t < mus.length; t++) { double z = 0; for (double x : mus[t]) z += x; double[] r = mus[t].clone(); for (int i = 0; i < r.length; i++) r[i] /= z; ms[t] = Mat.row(r); }
        double z = 0;
        for (double x : w) z += x;
        double[] ww = w.clone();
        for (int i = 0; i < ww.length; i++) ww[i] /= z;
        return new Setting(ms, Mat.row(ww));
    }

    private static Mat constant(int r, int c, double x) {
        Mat m = new Mat(r, c);
        Arrays.fill(m.v, x);
        return m;
    }

    /** Opérateur de marche P [n x n]. */
    public Mat operator(FocusGraph g, Mat mu) {
        int n = g.size();
        Mat[] st = g.operatorStacks();
        Mat U = Ops.reshape(Ops.matmul(Ops.sigmoid(gateUp), st[0]), 1, n * n);
        Mat D = Ops.reshape(Ops.matmul(Ops.sigmoid(gateDown), st[1]), 1, n * n);
        Mat L = Ops.reshape(Ops.matmul(Ops.sigmoid(gateLat), st[2]), 1, n * n);
        Mat I = new Mat(1, n * n);
        for (int i = 0; i < n; i++) I.v[i * n + i] = 1.0;
        Mat stack = Ops.concatRows(List.of(I, U, D, L));
        return Ops.reshape(Ops.matmul(mu, stack), n, n);
    }

    /** scalaire [1 x 1] (différentiable) fois matrice. */
    public static Mat scaleBy(Mat s, Mat x) {
        return Ops.reshape(Ops.matmul(s, Ops.reshape(x, 1, x.r * x.c)), x.r, x.c);
    }

    /** Proximité structurelle rho [m x n] de focales F0 [m x n] (une focale par ligne) : rho = sum_m w_m F0 P_1 ... P_m. */
    public Mat proximity(FocusGraph g, Mat F0, Setting s) {
        int T = Math.min(hops, s.mus().length), maxHop = s.w().c - 1;
        Mat cur = F0, acc = scaleBy(Ops.sliceCols(s.w(), 0, 1), cur);
        for (int m = 1; m <= Math.min(T, maxHop); m++) {
            cur = Ops.matmul(cur, operator(g, s.mus()[m - 1]));
            acc = Ops.add(acc, scaleBy(Ops.sliceCols(s.w(), m, m + 1), cur));
        }
        return acc;
    }

    /** Un pas de déplacement de focale (zoom avant/arrière, latéral) : f P renormalisée. Ne modifie jamais le graphe. */
    public Mat move(FocusGraph g, Mat f, Mat mu) { return Ops.normRows(Ops.matmul(f, operator(g, mu))); }

    public Mat zoomIn(FocusGraph g, Mat f) { return move(g, f, Mat.row(0, 0, 1, 0)); }
    public Mat zoomOut(FocusGraph g, Mat f) { return move(g, f, Mat.row(0, 1, 0, 0)); }
    public Mat lateral(FocusGraph g, Mat f) { return move(g, f, Mat.row(0, 0, 0, 1)); }

    /** Mélange de plusieurs focales simultanées : sum_k pi_k rho_k (pi = distribution sur les focales). */
    public Mat mix(List<Mat> rhos, double[] pi) {
        Mat acc = null;
        for (int k = 0; k < rhos.size(); k++) {
            Mat t = Ops.scale(rhos.get(k), pi[k]);
            acc = acc == null ? t : Ops.add(acc, t);
        }
        return acc;
    }
}
