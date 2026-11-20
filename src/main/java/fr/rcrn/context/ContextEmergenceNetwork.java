package fr.rcrn.context;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/**
 * Réseau d'ÉMERGENCE contextuelle : à partir des concepts actifs (faits, résultats, contextes précédents), de l'objectif, du
 * contexte courant et d'un éventuel contexte rappelé de la mémoire, il produit :
 *   - des scores de pertinence sur les concepts actifs (attention multi-têtes avec relations du graphe) -> les CONSTITUANTS ;
 *   - une représentation candidate (à composer ensuite avec les constituants par le moteur de composition RCRN) ;
 *   - une porte d'acceptation (maintenir / modifier le contexte actif).
 * Il n'impose aucun nombre de contextes : le résultat est un vecteur construit, pas une classe parmi une liste.
 */
public final class ContextEmergenceNetwork {
    public static final int NREL = 4;       // FOCUS, DERIVED, CONSUMED, CONTEXTE
    private final ContextualAttention attn;
    private final Mlp query, cand;
    private final LayerNormLayer ln;
    private final Linear gate;

    public static final class Output {
        public Mat weights;      // [1 × n] pertinence des concepts actifs
        public Mat candidate;    // [1 × d]
        public Mat gate;         // [1 × 1] dans (0,1)
    }

    public ContextEmergenceNetwork(ParamStore ps, int d, int hidden, int heads, Random rnd) {
        attn = new ContextualAttention(ps, "emerge.attn", d, heads, NREL, true, false, rnd);
        query = new Mlp(ps, "emerge.q", 3 * d, hidden, d, rnd);
        cand = new Mlp(ps, "emerge.cand", 4 * d, hidden, d, rnd);
        ln = new LayerNormLayer(ps, "emerge.ln", d);
        gate = new Linear(ps, "emerge.gate", 3 * d, 1, rnd);
        for (int j = 0; j < gate.b.v.length; j++) gate.b.v[j] = 1.0;           // par défaut, on accepte la proposition
    }

    public Output forward(Mat nodes, double[][][] rel, Mat goal, Mat current, Mat retrieved) {
        Mat q = query.forward(Ops.concatCols(List.of(goal, current, retrieved)));
        ContextualAttention.Result a = attn.forward(q, nodes, rel, null, null, null);
        Output o = new Output();
        o.weights = a.weights;
        o.candidate = ln.forward(cand.forward(Ops.concatCols(List.of(a.out, goal, current, retrieved))));
        o.gate = Ops.sigmoid(gate.forward(Ops.concatCols(List.of(a.out, goal, current))));
        return o;
    }
}
