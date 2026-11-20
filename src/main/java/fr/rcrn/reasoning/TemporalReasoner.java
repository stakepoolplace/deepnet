package fr.rcrn.reasoning;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.WorldVocabulary;

import java.util.List;
import java.util.Random;

/**
 * Module temporel NEURONAL : choix de l'opération (retrancher / ajouter) et lecture des valeurs (heure, durée) depuis
 * les embeddings. Le calcul exact (TemporalOracle) n'est jamais appelé ici : il sert uniquement à noter les résultats.
 */
public final class TemporalReasoner {
    public static final int SUB = 0, ADD = 1, HOURS = WorldVocabulary.MAX_HOUR + 1, DURS = WorldVocabulary.MAX_DUR + 1;
    private final Mlp opHead;
    private final Linear timeHead, durHead;

    public TemporalReasoner(ParamStore ps, int d, int hidden, Random rnd) {
        opHead = new Mlp(ps, "temporal.op", 2 * d + 2, hidden, 2, rnd);
        timeHead = new Linear(ps, "temporal.hour", d, HOURS, rnd);
        durHead = new Linear(ps, "temporal.dur", d, DURS, rnd);
    }

    /** Logits [1×2] de l'opération ; beforeRel/afterRel = relation structurelle de l'opérande avec la pointe de chaîne. */
    public Mat operationLogits(Mat time, Mat duration, double beforeRel, double afterRel) {
        Mat rel = Mat.row(beforeRel, afterRel);
        return opHead.forward(Ops.concatCols(List.of(time, duration, rel)));
    }

    public Mat hourLogits(Mat emb) { return timeHead.forward(emb); }
    public Mat durationLogits(Mat emb) { return durHead.forward(emb); }

    public static int argmax(Mat row) {
        int b = 0;
        for (int j = 1; j < row.c; j++) if (row.v[j] > row.v[b]) b = j;
        return b;
    }
}
