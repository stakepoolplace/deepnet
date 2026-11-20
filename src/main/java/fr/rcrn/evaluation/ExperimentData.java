package fr.rcrn.evaluation;

import fr.rcrn.world.*;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.Set;
import java.util.List;

/**
 * Jeux de données du benchmark temporel, SÉPARÉS strictement :
 *  - TRAIN / VALIDATION : domaine transport, profondeurs 1-3, uniquement des couples (heure, durée) « vus » ;
 *  - TEST (graines fixes, jamais utilisées pour l'entraînement ni la sélection) :
 *      IID, COMP (>= 1 couple jamais vu), DEPTH (profondeurs 4-6), DEPTH_COMP, TRANSFER (domaine livraison).
 */
public final class ExperimentData {
    public static final long TEST_SEED = 880_000L;   // les graines d'entraînement/validation sont dérivées d'autres valeurs

    public final List<TemporalScenario> train, validation, validationDepth, exposure;
    public final List<TemporalScenario> testIid, testComp, testDepth, testDepthComp, testTransfer;

    public ExperimentData(long seed, int trainPerDepth) {
        // 1. jeux de TEST (graines fixes, identiques pour toutes les graines d'entraînement)
        testIid = make(TEST_SEED + 1, 150, new int[] { 1, 2, 3 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, Set.of());
        testComp = make(TEST_SEED + 2, 150, new int[] { 1, 2, 3 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.AT_LEAST_ONE_UNSEEN, Set.of());
        testDepth = make(TEST_SEED + 3, 100, new int[] { 4, 5, 6 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, Set.of());
        testDepthComp = make(TEST_SEED + 4, 100, new int[] { 4, 5, 6 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.AT_LEAST_ONE_UNSEEN, Set.of());
        testTransfer = make(TEST_SEED + 5, 100, new int[] { 1, 2, 3 }, WorldVocabulary.DOMAIN_DELIVERY, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, Set.of());
        // 2. tout le reste EXCLUT par construction les scénarios de test (aucune fuite possible) et ne se recoupe pas entre eux
        Set<String> taken = new HashSet<>();
        for (List<TemporalScenario> l : List.of(testIid, testComp, testDepth, testDepthComp, testTransfer))
            for (TemporalScenario s : l) taken.add(signature(s));
        train = make(10_000 + seed, trainPerDepth, new int[] { 1, 2, 3 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, taken);
        for (TemporalScenario s : train) taken.add(signature(s));
        validation = make(20_000 + seed, 100, new int[] { 1, 2, 3 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, taken);
        for (TemporalScenario s : validation) taken.add(signature(s));
        // jeu de DÉVELOPPEMENT (profondeur 4, graine distincte du TEST) : sert à choisir entre designs, jamais à entraîner
        validationDepth = make(40_000 + seed, 100, new int[] { 4 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, taken);
        exposure = make(30_000 + seed, 100, new int[] { 1, 2 }, WorldVocabulary.DOMAIN_DELIVERY, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN, taken);
    }

    public static List<TemporalScenario> make(long seed, int perDepth, int[] depths, String domain, TemporalScenarioGenerator.PairPolicy pol) {
        return make(seed, perDepth, depths, domain, pol, Set.of());
    }

    /** Génère perDepth scénarios par profondeur en écartant tout scénario dont la signature figure dans `exclude`. */
    public static List<TemporalScenario> make(long seed, int perDepth, int[] depths, String domain, TemporalScenarioGenerator.PairPolicy pol, Set<String> exclude) {
        TemporalScenarioGenerator g = new TemporalScenarioGenerator(seed);
        List<TemporalScenario> out = new ArrayList<>();
        for (int d : depths) {
            int made = 0, i = 0;
            while (made < perDepth) {
                TemporalScenario s = g.generate(d, domain, i++ % 2 == 0 ? TemporalScenario.Direction.BACKWARD : TemporalScenario.Direction.FORWARD, pol);
                if (exclude.contains(signature(s))) continue;
                out.add(s);
                made++;
            }
        }
        return out;
    }

    /** Aucun scénario de test ne doit être identique à un scénario d'entraînement (anti-fuite). */
    public static String signature(TemporalScenario s) {
        StringBuilder sb = new StringBuilder(s.domain + "|" + s.direction + "|" + s.anchorEvent + "|" + s.anchorHour);
        for (TemporalScenario.DurationFact f : s.facts) sb.append("|").append(f.role).append(":").append(f.duration).append(f.required ? "R" + f.chainIndex : "x");
        return sb.toString();
    }
}
