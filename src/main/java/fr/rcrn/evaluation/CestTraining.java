package fr.rcrn.evaluation;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import fr.rcrn.world.cest.GoalGenerator;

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

    /**
     * Recettes d'entraînement issues du protocole RELATIONAL_RELIABILITY (INTEGRATION_PREREGISTRATION.md). {@link #train} (historique) reste inchangé.
     * BASELINE = recette d'origine ; STRUCTURAL_CORPUS = 1000 sessions d'origine + 500 sessions à chaînes concurrentes (bras D) ;
     * SUPERVISED_AUGMENTATION = partenaires étiquetés (distracteurs, identifiants permutés, relation modifiée ; bras C') ; STRUCTURAL_AUGMENTED = les deux (bras F1).
     */
    public enum Recipe { BASELINE, STRUCTURAL_CORPUS, SUPERVISED_AUGMENTATION, STRUCTURAL_AUGMENTED }

    public static boolean usesStructuralCorpus(Recipe r) { return r == Recipe.STRUCTURAL_CORPUS || r == Recipe.STRUCTURAL_AUGMENTED; }

    public static RelationalTraining.Mode partnerMode(Recipe r) {
        return r == Recipe.SUPERVISED_AUGMENTATION || r == Recipe.STRUCTURAL_AUGMENTED ? RelationalTraining.Mode.SUPERVISED_AUGMENTATION : RelationalTraining.Mode.NONE;
    }

    /** Sessions d'entraînement d'une recette (déterministe pour (data, seed)). */
    public static List<CestSession> sessionsFor(Recipe r, CestData data, long seed) {
        List<CestSession> s = new ArrayList<>(data.train);
        if (!usesStructuralCorpus(r)) return s;
        Collections.shuffle(s, new Random(1000 + seed));
        List<CestSession> out = new ArrayList<>(s.subList(0, 1000));
        out.addAll(GoalGenerator.structuralSessions(seed, 500));
        return out;
    }

    /** Entraîne selon une recette, dernier instantané (aucune sélection) ; mêmes époques que la recette d'origine par défaut. */
    public static ModelTrainer.History trainRecipe(CestModel m, CestData data, Recipe r, int epochs, Consumer<String> log) {
        List<ModelTrainer.Sample> samples = RelationalTraining.samples(m, sessionsFor(r, data, m.cfg.seed), data.exposure, partnerMode(r), 1.0, m.cfg.seed);
        return ModelTrainer.train(m.ps, samples, epochs, m.cfg.batchSize, m.cfg.lr, m.cfg.clipNorm, m.cfg.seed, null, 2, log);
    }

    public static ModelTrainer.History train(CestModel m, CestData data, int epochs, boolean withExposure, Consumer<String> log) {
        return ModelTrainer.train(m.ps, samples(m, data, withExposure), epochs, m.cfg.batchSize, m.cfg.lr, m.cfg.clipNorm, m.cfg.seed,
                ps -> CestMetrics.evaluate(m, data.validation, true, false).endToEnd(), 2, log);
    }
}
