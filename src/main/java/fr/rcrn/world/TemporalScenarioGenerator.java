package fr.rcrn.world;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Générateur de scénarios temporels. Un couple (heure courante, durée) est « vu » ou « non vu » selon une fonction
 * de hachage déterministe : l'entraînement n'utilise QUE des couples vus ; les jeux de test peuvent exiger au moins
 * un couple non vu (généralisation compositionnelle) et/ou des profondeurs jamais rencontrées.
 */
public final class TemporalScenarioGenerator {
    public enum PairPolicy { ONLY_SEEN, AT_LEAST_ONE_UNSEEN, ANY }

    private final Random rnd;

    public TemporalScenarioGenerator(long seed) { this.rnd = new Random(seed); }

    /** Couple (heure, durée) autorisé à l'entraînement : environ 80 % des couples. */
    public static boolean seenPair(int hour, int duration) {
        return Math.floorMod(hour * 7 + duration * 3 + hour * duration, 5) != 0;
    }

    public TemporalScenario generate(int depth, String domain, TemporalScenario.Direction dir, PairPolicy policy) {
        for (int attempt = 0; attempt < 10_000; attempt++) {
            TemporalScenario s = tryGenerate(depth, domain, dir, policy);
            if (s != null) return s;
        }
        throw new IllegalStateException("impossible de générer un scénario (profondeur " + depth + ", " + policy + ")");
    }

    private TemporalScenario tryGenerate(int depth, String domain, TemporalScenario.Direction dir, PairPolicy policy) {
        boolean back = dir == TemporalScenario.Direction.BACKWARD;
        int maxDur = depth <= 3 ? 4 : 3;
        int[] d = new int[depth];
        int sum = 0;
        for (int i = 0; i < depth; i++) { d[i] = 1 + rnd.nextInt(maxDur); sum += d[i]; }
        int h0;
        if (back) { if (sum > WorldVocabulary.MAX_HOUR) return null; h0 = sum + rnd.nextInt(WorldVocabulary.MAX_HOUR - sum + 1); }
        else { if (sum > WorldVocabulary.MAX_HOUR) return null; h0 = rnd.nextInt(WorldVocabulary.MAX_HOUR - sum + 1); }
        // couples (heure courante, durée) rencontrés pendant la dérivation
        boolean anyUnseen = false, allSeen = true;
        int cur = h0;
        List<TemporalScenario.GoldStep> gold = new ArrayList<>();
        for (int i = 0; i < depth; i++) {
            int next = back ? cur - d[i] : cur + d[i];
            boolean seen = seenPair(cur, d[i]);
            anyUnseen |= !seen;
            allSeen &= seen;
            gold.add(new TemporalScenario.GoldStep(i + 1, cur, d[i], next, back));
            cur = next;
        }
        if (policy == PairPolicy.ONLY_SEEN && !allSeen) return null;
        if (policy == PairPolicy.AT_LEAST_ONE_UNSEEN && !anyUnseen) return null;

        List<String> roles = new ArrayList<>(domain.equals(WorldVocabulary.DOMAIN_TRANSPORT)
                ? WorldVocabulary.TRANSPORT_ROLES : WorldVocabulary.DELIVERY_ROLES);
        Collections.shuffle(roles, rnd);
        int maxDistr = Math.min(3, roles.size() - depth);
        int distractors = maxDistr <= 0 ? 0 : 1 + rnd.nextInt(maxDistr);
        List<String> anchors = domain.equals(WorldVocabulary.DOMAIN_TRANSPORT)
                ? WorldVocabulary.TRANSPORT_ANCHORS : WorldVocabulary.DELIVERY_ANCHORS;
        TemporalScenario s = new TemporalScenario(domain, dir, anchors.get(rnd.nextInt(anchors.size())), h0, depth, anyUnseen);
        List<TemporalScenario.DurationFact> facts = new ArrayList<>();
        for (int i = 0; i < depth; i++) facts.add(new TemporalScenario.DurationFact(roles.get(i), d[i], true, i + 1));
        for (int j = 0; j < distractors; j++)
            facts.add(new TemporalScenario.DurationFact(roles.get(depth + j), 1 + rnd.nextInt(WorldVocabulary.MAX_DUR), false, -1));
        Collections.shuffle(facts, rnd);
        s.facts.addAll(facts);
        s.gold.addAll(gold);
        return s;
    }
}
