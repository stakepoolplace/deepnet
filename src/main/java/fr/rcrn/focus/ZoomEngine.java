package fr.rcrn.focus;

import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Moteur de zoom attentionnel, générique. Il n'utilise que : les embeddings, la structure typée du graphe, un vecteur de CONTRÔLE
 * (objectif, tâche, résultats antérieurs…) et des paramètres appris. Aucun nom de concept, aucun domaine, aucune condition.
 *
 * Une focale est une distribution f sur les nœuds. Un réglage de zoom = (mu, lambda) :
 *   mu  = mélange (reste, monter, descendre, latéral) -> DIRECTION de déplacement dans la hiérarchie ;
 *   lambda = résolution : poids des marches de longueur m, w_m = softmax_m(-lambda m) -> ÉTENDUE (continue, non discrète).
 * Proximité structurelle : rho = sum_m w_m f P^m, avec P = mu_0 I + mu_1 U + mu_2 D + mu_3 L. P est une marche aléatoire : elle est
 * définie pour n'importe quel graphe (plusieurs parents, relations transversales, cycles) et reste bornée (sous-stochastique).
 * Les opérateurs U/D/L sont des sommes de matrices par type de relation pondérées par des portes APPRISES sigmoid(g_r).
 */
public final class ZoomEngine {
    public static final int DIRECTIONS = 4;      // reste, monter, descendre, latéral
    public final int d, hops;
    private final Param gateUp, gateDown, gateLat;
    private final Mlp policy;

    public record Setting(Mat mu, Mat lambda) { }

    public ZoomEngine(ParamStore ps, String name, int d, int hidden, int relationTypes, int hops, Random rnd) {
        this.d = d;
        this.hops = hops;
        gateUp = ps.add(Param.constant(name + ".gateUp", 1, relationTypes, 2.0));
        gateDown = ps.add(Param.constant(name + ".gateDown", 1, relationTypes, 2.0));
        gateLat = ps.add(Param.constant(name + ".gateLat", 1, relationTypes, 2.0));
        policy = new Mlp(ps, name + ".policy", d, hidden, DIRECTIONS + 1, rnd);
    }

    /** Politique de zoom appris : contrôle [1 x d] -> (mu, lambda). */
    public Setting setting(Mat control) {
        Mat out = policy.forward(control);
        Mat mu = Ops.softmaxRows(Ops.sliceCols(out, 0, DIRECTIONS));
        Mat lambda = Ops.add(Ops.scale(Ops.sigmoid(Ops.sliceCols(out, DIRECTIONS, DIRECTIONS + 1)), 3.0), constant(1, 1, 0.1));
        return new Setting(mu, lambda);
    }

    /** Réglage explicite (tests, navigation par commande). */
    public static Setting fixed(double stay, double up, double down, double lateral, double lambda) {
        double s = stay + up + down + lateral;
        return new Setting(Mat.row(stay / s, up / s, down / s, lateral / s), Mat.row(lambda));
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

    /** Poids des marches [1 x (hops+1)] : softmax(-lambda m). lambda grand = focale étroite, petit = large. */
    public Mat kernelWeights(Mat lambda) {
        Mat neg = new Mat(1, hops + 1);
        for (int m = 0; m <= hops; m++) neg.v[m] = -m;
        return Ops.softmaxRows(Ops.matmul(lambda, neg));
    }

    /** scalaire [1 x 1] (différentiable) fois matrice. */
    static Mat scaleBy(Mat s, Mat x) {
        return Ops.reshape(Ops.matmul(s, Ops.reshape(x, 1, x.r * x.c)), x.r, x.c);
    }

    /** Proximité structurelle rho [m x n] de focales F0 [m x n] (une focale par ligne). */
    public Mat proximity(FocusGraph g, Mat F0, Setting s) {
        Mat P = operator(g, s.mu());
        Mat w = kernelWeights(s.lambda());
        Mat cur = F0, acc = scaleBy(Ops.sliceCols(w, 0, 1), cur);
        for (int m = 1; m <= hops; m++) {
            cur = Ops.matmul(cur, P);
            acc = Ops.add(acc, scaleBy(Ops.sliceCols(w, m, m + 1), cur));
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
