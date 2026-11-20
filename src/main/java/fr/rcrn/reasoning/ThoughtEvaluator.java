package fr.rcrn.reasoning;

import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/**
 * Évaluateur de pensées (validation NEURONALE : apprise) : estime la plausibilité d'une composition candidate à partir
 * de la pensée construite et de ses deux opérandes. Distinct du validateur symbolique (oracle/simulateur).
 */
public final class ThoughtEvaluator {
    private final Mlp net;

    public ThoughtEvaluator(ParamStore ps, int d, int hidden, Random rnd) {
        net = new Mlp(ps, "eval", 3 * d, hidden, 1, rnd);
    }

    /** Logit de plausibilité [1×1]. */
    public Mat logit(Mat thought, Mat timeOperand, Mat durationOperand) {
        return net.forward(Ops.concatCols(List.of(thought, timeOperand, durationOperand)));
    }
}
