package fr.rcrn.math;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;

/** Sélection NEURONALE de l'opération (ADD, SUB, MUL, CMP, CONV, NONE) à partir des opérandes, du contexte et de la compétence activée. */
public final class MathematicalOperationSelector {
    public static final Operation[] OPS = Operation.values();     // ADD, SUB, MUL, CMP, CONV, NONE
    private final Mlp net;

    public MathematicalOperationSelector(ParamStore ps, int d, int hidden, Random rnd) {
        net = new Mlp(ps, "opsel", 6 * d, hidden, OPS.length, rnd);
    }

    /** `recalled` : contexte rappelé de la mémoire (vecteur nul quand il n'y a pas de mémoire). */
    public Mat logits(Mat a, Mat b, Mat context, Mat skill, Mat pooled, Mat recalled) {
        return net.forward(Ops.concatCols(List.of(a, b, context, skill, pooled, recalled)));
    }

    public static Operation decode(Mat logits) {
        int best = 0;
        for (int j = 1; j < logits.c; j++) if (logits.v[j] > logits.v[best]) best = j;
        return OPS[best];
    }
}
