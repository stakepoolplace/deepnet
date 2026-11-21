package fr.rcrn.neural;

import fr.rcrn.focus.ZoomEngine;
import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/**
 * Liaison rôle / entité (option {@link CestConfig#roleBinding}) : deux voies SÉPARÉES liées par une mémoire clé-valeur temporaire.
 *
 *  - voie STRUCTURE : pour chaque candidat f, le mot de relation (embedding du prédicat) et 4 indicateurs observables du graphe produisent une distribution
 *    a_f sur R rôles latents. Elle ne reçoit AUCUNE information sur le sujet, la valeur, l'unité ou le domaine (garanti par la signature des méthodes) ;
 *  - DEMANDE : le jeton d'objectif seul produit une distribution b sur les mêmes rôles ;
 *  - voie CONTENU : le vecteur du sujet est projeté (u) ; la similitude d'entité est -||u_f - u_but||² / roleDim ;
 *  - mémoire associative : clé du candidat = (a_f, u_f), requête = (b, u_but) ; score s_f = gammaR * log(b.a_f + eps) + gammaE * sim(u_f, u_but) ;
 *    lecture « rôle -> entité » = softmax(s) ; lecture inverse « entité -> rôle » = somme w_f a_f.
 * Aucune affectation de rôle n'est fournie : a_f et b sont des variables latentes apprises. Tous les paramètres s'appellent rb.* et sont créés en dernier.
 */
public final class RoleBinder {
    public static final int NFLAGS = 4;
    public final int d, slots, dim;
    public final double eps;
    private final Linear predEnc, flagEnc, roleOut, goalEnc, goalOut, entEnc, bindOut;
    private final Param gammaR, gammaE, gate;

    public RoleBinder(ParamStore ps, int d, CestConfig cfg, Random rnd) {
        this.d = d;
        this.slots = cfg.roleSlots;
        this.dim = cfg.roleDim;
        this.eps = cfg.roleEps;
        predEnc = new Linear(ps, "rb.pred", d, dim, rnd);
        flagEnc = new Linear(ps, "rb.flags", NFLAGS, dim, rnd);
        roleOut = new Linear(ps, "rb.role", dim, slots, rnd);
        goalEnc = new Linear(ps, "rb.goal", d, dim, rnd);
        goalOut = new Linear(ps, "rb.demand", dim, slots, rnd);
        entEnc = new Linear(ps, "rb.ent", d, dim, rnd);
        bindOut = new Linear(ps, "rb.out", 2 * dim, d, rnd);
        gammaR = ps.add(Param.constant("rb.gammaR", 1, 1, 1.0));
        gammaE = ps.add(Param.constant("rb.gammaE", 1, 1, 1.0));
        gate = ps.add(Param.constant("rb.gate", 1, d, 0.0));
    }

    /** Résultat d'une liaison pour k candidats. */
    public static final class Binding {
        /** [1 x k] scores de la mémoire (biais du pointeur A) ; [1 x k] poids de lecture ; [k x R] affectations a_f ; [1 x R] demande b ; [1 x d] lecture à ajouter au pooled. */
        public Mat scores, weights, assign, demand, pooledAdd;
    }

    /** Voie STRUCTURE : [k x d] embeddings de prédicat, [k x 4] indicateurs -> (roleFeat [k x dim], a [k x R]). */
    public Mat roleFeat(Mat predEmb, Mat flags) { return Ops.tanh(Ops.add(predEnc.forward(predEmb), flagEnc.forward(flags))); }

    public Mat assign(Mat roleFeat) { return Ops.softmaxRows(roleOut.forward(roleFeat)); }

    /** Demande : [1 x d] embedding du jeton d'objectif -> [1 x R]. */
    public Mat demand(Mat goalTok) { return Ops.softmaxRows(goalOut.forward(Ops.tanh(goalEnc.forward(goalTok)))); }

    /** Voie CONTENU : [k x d] vecteurs de sujet -> [k x dim]. */
    public Mat entity(Mat subj) { return Ops.tanh(entEnc.forward(subj)); }

    /** Liaison complète. @param predEmb [k x d] ; @param flags [k x 4] ; @param subj [k x d] ; @param goalTok [1 x d] ; @param goalSubj [1 x d] */
    public Binding bind(Mat predEmb, Mat flags, Mat subj, Mat goalTok, Mat goalSubj) {
        int k = predEmb.r;
        Mat rf = roleFeat(predEmb, flags);
        Mat a = assign(rf);
        Mat b = demand(goalTok);
        Mat u = entity(subj), ug = entity(goalSubj);
        Mat overlap = Ops.matmul(a, Ops.transpose(b));                                 // [k x 1]
        Mat sRole = ZoomEngine.scaleBy(gammaR, Ops.logEps(overlap, eps));
        Mat diff = Ops.sub(u, Ops.repeatRows(ug, k));
        Mat ones = new Mat(dim, 1);
        java.util.Arrays.fill(ones.v, 1.0 / dim);
        Mat sEnt = ZoomEngine.scaleBy(gammaE, Ops.scale(Ops.matmul(Ops.mul(diff, diff), ones), -1.0));   // -||u - u_but||² / dim, [k x 1]
        Mat s = Ops.transpose(Ops.add(sRole, sEnt));                                   // [1 x k]
        Binding r = new Binding();
        r.scores = s;
        r.weights = Ops.softmaxRows(s);
        r.assign = a;
        r.demand = b;
        Mat boundRole = Ops.matmul(r.weights, rf), boundEnt = Ops.matmul(r.weights, u);
        r.pooledAdd = Ops.mul(gate, bindOut.forward(Ops.concatCols(List.of(boundRole, boundEnt))));
        return r;
    }
}
