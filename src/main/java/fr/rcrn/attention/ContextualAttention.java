package fr.rcrn.attention;

import fr.rcrn.neural.ad.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Attention contextuelle multi-têtes sur des concepts :
 *
 *   A_h = softmax( Q_h K_h^T / sqrt(d_h) + B_relations + B_contexte + B_objectif )
 *
 *  - B_relations : somme_r theta[h][r] * R_r(i,j), où R_r indique la présence d'une relation de type r entre le
 *    candidat j et les concepts "graines" de la requête i (caractéristiques OBSERVABLES du graphe ; les poids
 *    theta sont APPRIS, jamais fixés à la main) ;
 *  - B_contexte / B_objectif : (ctx W_c^h) K_h^T et (goal W_g^h) K_h^T, termes appris dépendant du contexte et de l'objectif.
 * Les trois biais sont désactivables (variante D de l'évaluation : attention sans mécanisme contextuel).
 */
public final class ContextualAttention {
    public final int d, heads, dh, nRel;
    public final boolean useRel, useCtx;
    private final Param[] wq, wk, wv, wc, wg;
    private final Param wo, theta;
    /** Poids appris (par tête) d'un biais additif DIFFÉRENTIABLE fourni à forward (a priori de focale) ; null si non demandé. */
    private Param beta;

    public static final class Result {
        public Mat out;            // [nq × d]
        public Mat weights;        // [nq × nk] moyenne des têtes
        public Mat[] headWeights;  // par tête
    }

    public ContextualAttention(ParamStore ps, String name, int d, int heads, int nRel,
                               boolean useRel, boolean useCtx, Random rnd) {
        if (d % heads != 0) throw new IllegalArgumentException("d doit être multiple du nombre de têtes");
        this.d = d;
        this.heads = heads;
        this.dh = d / heads;
        this.nRel = nRel;
        this.useRel = useRel && nRel > 0;
        this.useCtx = useCtx;
        wq = new Param[heads]; wk = new Param[heads]; wv = new Param[heads];
        wc = new Param[heads]; wg = new Param[heads];
        for (int h = 0; h < heads; h++) {
            wq[h] = ps.add(Param.xavier(name + ".wq" + h, d, dh, rnd));
            wk[h] = ps.add(Param.xavier(name + ".wk" + h, d, dh, rnd));
            wv[h] = ps.add(Param.xavier(name + ".wv" + h, d, dh, rnd));
            if (this.useCtx) {
                wc[h] = ps.add(Param.xavier(name + ".wc" + h, d, dh, rnd));
                wg[h] = ps.add(Param.xavier(name + ".wg" + h, d, dh, rnd));
            }
        }
        wo = ps.add(Param.xavier(name + ".wo", d, d, rnd));
        theta = this.useRel ? ps.add(Param.normal(name + ".theta", heads, nRel, 0.1, rnd)) : null;
    }

    /** Variante avec biais de focale appris : ajoute le paramètre beta (1 x têtes, init 1). Les autres constructeurs sont inchangés. */
    public ContextualAttention(ParamStore ps, String name, int d, int heads, int nRel, boolean useRel, boolean useCtx, boolean focusBias, Random rnd) {
        this(ps, name, d, heads, nRel, useRel, useCtx, rnd);
        if (focusBias) beta = ps.add(Param.constant(name + ".beta", 1, heads, 1.0));
    }

    /**
     * @param q       requêtes [nq × d]
     * @param k       clés/valeurs (nœuds) [nk × d]
     * @param rel     caractéristiques de relation rel[r][i][j] (peut être null si useRel == false)
     * @param ctx     vecteur de contexte [1 × d] ou null
     * @param goal    vecteur d'objectif [1 × d] ou null
     * @param keyMask clés autorisées (null = toutes)
     */
    public Result forward(Mat q, Mat k, double[][][] rel, Mat ctx, Mat goal, boolean[] keyMask) {
        return forward(q, k, rel, ctx, goal, keyMask, null);
    }

    /** Variante avec masque additif [nq × nk] (par ex. masque causal : -1e9 pour j > i). */
    public Result forward(Mat q, Mat k, double[][][] rel, Mat ctx, Mat goal, boolean[] keyMask, double[][] additive) {
        return forward(q, k, rel, ctx, goal, keyMask, additive, null);
    }

    /** @param focusBias biais différentiable [nq x nk] (par ex. log de la proximité de focale), pondéré par beta[h] ; ignoré si beta n'existe pas */
    public Result forward(Mat q, Mat k, double[][][] rel, Mat ctx, Mat goal, boolean[] keyMask, double[][] additive, Mat focusBias) {
        final int nq = q.r, nk = k.r;
        Mat addMat = null;
        if (additive != null) {
            addMat = new Mat(nq, nk);
            for (int i = 0; i < nq; i++) System.arraycopy(additive[i], 0, addMat.v, i * nk, nk);
        }
        Mat relFlat = null;
        if (useRel) {
            if (rel == null || rel.length != nRel) throw new IllegalArgumentException("caractéristiques de relation attendues : " + nRel);
            relFlat = new Mat(nq * nk, nRel);
            for (int r = 0; r < nRel; r++)
                for (int i = 0; i < nq; i++)
                    for (int j = 0; j < nk; j++) relFlat.v[(i * nk + j) * nRel + r] = rel[r][i][j];
        }
        Mat maskRow = null;
        if (keyMask != null) {
            maskRow = new Mat(1, nk);
            for (int j = 0; j < nk; j++) maskRow.v[j] = keyMask[j] ? 0.0 : -1e9;
        }
        List<Mat> outs = new ArrayList<>();
        Mat[] hw = new Mat[heads];
        Mat sum = null;
        final double inv = 1.0 / Math.sqrt(dh);
        for (int h = 0; h < heads; h++) {
            Mat qh = Ops.matmul(q, wq[h]);
            Mat kh = Ops.matmul(k, wk[h]);
            Mat vh = Ops.matmul(k, wv[h]);
            Mat khT = Ops.transpose(kh);
            Mat s = Ops.scale(Ops.matmul(qh, khT), inv);
            if (useRel) {
                Mat thetaH = Ops.transpose(Ops.sliceRows(theta, h, h + 1));            // [nRel × 1]
                s = Ops.add(s, Ops.reshape(Ops.matmul(relFlat, thetaH), nq, nk));
            }
            if (useCtx && ctx != null) s = Ops.addRow(s, Ops.matmul(Ops.matmul(ctx, wc[h]), khT));
            if (useCtx && goal != null) s = Ops.addRow(s, Ops.matmul(Ops.matmul(goal, wg[h]), khT));
            if (maskRow != null) s = Ops.addRow(s, maskRow);
            if (addMat != null) s = Ops.add(s, addMat);
            if (focusBias != null && beta != null) s = Ops.add(s, Ops.reshape(Ops.matmul(Ops.reshape(focusBias, nq * nk, 1), Ops.sliceCols(beta, h, h + 1)), nq, nk));
            Mat a = Ops.softmaxRows(s);
            hw[h] = a;
            outs.add(Ops.matmul(a, vh));
            sum = (sum == null) ? a : Ops.add(sum, a);
        }
        Result res = new Result();
        res.out = Ops.matmul(Ops.concatCols(outs), wo);
        res.weights = Ops.scale(sum, 1.0 / heads);
        res.headWeights = hw;
        return res;
    }

    /** Poids theta appris pour (tête, relation) ; utile pour inspecter ce que l'attention a appris. */
    public double thetaValue(int head, int relFeature) { return theta == null ? 0.0 : theta.v[head * nRel + relFeature]; }
}
