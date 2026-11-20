package fr.rcrn.focus;

import fr.rcrn.neural.ad.*;

import java.util.Random;

/**
 * Attention modulée par la focale. Formulation (plus stable que la distance D(i,f,z) de la proposition initiale) :
 *
 *     a_i = softmax_i( q^T k_i / sqrt(d)  +  beta * log(rho_i + eps) )
 *
 * où rho = proximité structurelle (marche aléatoire pondérée par la focale, la direction et la résolution du zoom).
 * log(rho + eps) joue le rôle de -lambda D : c'est une DISTANCE DE DIFFUSION (log-probabilité de relier la focale au nœud i), définie
 * pour tout graphe (multi-parents, cycles), différentiable, bornée inférieurement par log(eps) : un nœud hors foyer garde toujours
 * une influence résiduelle (le rapport de poids maximal dû à la focale est borné par beta * log((1+eps)/eps)). beta est appris.
 */
public final class FocusAttention {
    public final int d;
    public final double eps;
    private final Param wq, wk, wv, beta;

    public static final class Result {
        public Mat out, weights;
    }

    public FocusAttention(ParamStore ps, String name, int d, double eps, Random rnd) {
        this.d = d;
        this.eps = eps;
        wq = ps.add(Param.xavier(name + ".wq", d, d, rnd));
        wk = ps.add(Param.xavier(name + ".wk", d, d, rnd));
        wv = ps.add(Param.xavier(name + ".wv", d, d, rnd));
        beta = ps.add(Param.constant(name + ".beta", 1, 1, 1.0));
    }

    public double beta() { return beta.v[0]; }

    /** @param rho proximité [nq x n] (null = attention sans focale) ; @param mask nœuds autorisés (null = tous) */
    public Result forward(Mat Q, Mat K, Mat rho, boolean[] mask) {
        Mat s = Ops.scale(Ops.matmul(Ops.matmul(Q, wq), Ops.transpose(Ops.matmul(K, wk))), 1.0 / Math.sqrt(d));
        if (rho != null) s = Ops.add(s, ZoomEngine.scaleBy(beta, Ops.logEps(rho, eps)));
        if (mask != null) {
            Mat m = new Mat(1, K.r);
            for (int j = 0; j < K.r; j++) m.v[j] = mask[j] ? 0.0 : -1e9;
            s = Ops.addRow(s, m);
        }
        Result r = new Result();
        r.weights = Ops.softmaxRows(s);
        r.out = Ops.matmul(r.weights, Ops.matmul(K, wv));
        return r;
    }
}
