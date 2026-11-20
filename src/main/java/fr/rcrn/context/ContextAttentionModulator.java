package fr.rcrn.context;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/**
 * Modulateur contextuel : combine PLUSIEURS contextes simultanément actifs en un vecteur de contexte [1 × d] qui alimente le terme
 * B_contexte de l'attention (voir ContextualAttention : (ctx · W_c) K^T). Les poids de combinaison sont appris (attention sur les
 * contextes, pondérée par leur niveau d'activation). Aucun biais prédéfini par catégorie : l'effet dépend de l'EMBEDDING du contexte.
 */
public final class ContextAttentionModulator {
    private final Linear scorer;
    private final int d;

    public static final class Result {
        public Mat vector;      // [1 × d]
        public Mat weights;     // [1 × n]
    }

    public ContextAttentionModulator(ParamStore ps, int d, Random rnd) {
        this.d = d;
        this.scorer = new Linear(ps, "modulator", 2 * d, 1, rnd);
    }

    public Result mix(List<Mat> contexts, double[] levels, Mat goal) {
        Result r = new Result();
        if (contexts.isEmpty()) {
            r.vector = new Mat(1, d);
            r.weights = new Mat(1, 1);
            return r;
        }
        List<Mat> scores = new java.util.ArrayList<>();
        for (int i = 0; i < contexts.size(); i++) {
            Mat s = scorer.forward(Ops.concatCols(List.of(goal, contexts.get(i))));
            Mat bias = new Mat(1, 1);
            bias.v[0] = Math.log(Math.max(1e-6, levels[i]));
            scores.add(Ops.add(s, bias));
        }
        r.weights = Ops.softmaxRows(Ops.concatCols(scores));
        r.vector = Ops.matmul(r.weights, Ops.concatRows(contexts));
        return r;
    }
}
