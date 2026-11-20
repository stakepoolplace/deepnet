package fr.rcrn.evaluation;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;
import java.util.function.Consumer;

/** Entraînement CEST : sessions complètes (forçage par la trace de référence), ancrage du domaine NEW sans supervision de raisonnement. */
public final class CestTraining {
    private CestTraining() { }

    public static List<ModelTrainer.Sample> samples(CestModel m, CestData data, boolean withExposure) {
        CestReasoner rr = new CestReasoner(m);
        List<ModelTrainer.Sample> out = new ArrayList<>();
        for (CestSession s : data.train) out.add(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)));
        if (withExposure) for (CestScenario e : data.exposure) out.add(() -> rr.groundingLoss(e));
        return out;
    }

    public static ModelTrainer.History train(CestModel m, CestData data, int epochs, boolean withExposure, Consumer<String> log) {
        return ModelTrainer.train(m.ps, samples(m, data, withExposure), epochs, m.cfg.batchSize, m.cfg.lr, m.cfg.clipNorm, m.cfg.seed,
                ps -> CestMetrics.evaluate(m, data.validation, true, false).endToEnd(), 2, log);
    }
}
