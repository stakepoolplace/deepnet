package fr.rcrn.world;

import java.util.ArrayList;
import java.util.List;

/**
 * Scénario de raisonnement temporel : un événement ancre à une heure donnée et des activités dont la durée doit être
 * retranchée (BACKWARD : « heure de départ au plus tard ») ou ajoutée (FORWARD : « heure d'arrivée »).
 * Les RELATIONS STRUCTURELLES (REQUIRES, BEFORE/AFTER) sont fournies par le générateur ; elles sont distinctes
 * des relations prédites par le modèle.
 */
public final class TemporalScenario {
    public enum Direction { BACKWARD, FORWARD }

    public static final class DurationFact {
        public final String role;
        public final int duration;
        public final boolean required;
        /** Position dans la chaîne (1..k) pour les faits requis, -1 pour les distracteurs. */
        public final int chainIndex;

        public DurationFact(String role, int duration, boolean required, int chainIndex) {
            this.role = role; this.duration = duration; this.required = required; this.chainIndex = chainIndex;
        }
    }

    /** Pas de dérivation de référence (oracle) : résultat attendu après avoir appliqué la durée chainIndex. */
    public static final class GoldStep {
        public final int chainIndex, operandHour, duration, resultHour;
        public final boolean subtract;

        public GoldStep(int chainIndex, int operandHour, int duration, int resultHour, boolean subtract) {
            this.chainIndex = chainIndex; this.operandHour = operandHour; this.duration = duration;
            this.resultHour = resultHour; this.subtract = subtract;
        }
    }

    public final String domain;            // WorldVocabulary.DOMAIN_*
    public final Direction direction;
    public final String anchorEvent;
    public final int anchorHour;
    /** Faits dans l'ordre d'insertion dans le graphe (mélangé : pas de fuite par la position). */
    public final List<DurationFact> facts = new ArrayList<>();
    public final List<GoldStep> gold = new ArrayList<>();
    public final int depth;
    public final boolean hasUnseenPair;

    public TemporalScenario(String domain, Direction dir, String anchorEvent, int anchorHour, int depth, boolean hasUnseenPair) {
        this.domain = domain; this.direction = dir; this.anchorEvent = anchorEvent;
        this.anchorHour = anchorHour; this.depth = depth; this.hasUnseenPair = hasUnseenPair;
    }

    public int answer() { return gold.isEmpty() ? anchorHour : gold.get(gold.size() - 1).resultHour; }

    public String goalConcept() {
        return direction == Direction.BACKWARD ? WorldVocabulary.GOAL_LATEST_DEPARTURE : WorldVocabulary.GOAL_EARLIEST_ARRIVAL;
    }

    public List<DurationFact> requiredInChainOrder() {
        List<DurationFact> r = new ArrayList<>();
        for (DurationFact f : facts) if (f.required) r.add(f);
        r.sort((a, b) -> Integer.compare(a.chainIndex, b.chainIndex));
        return r;
    }
}
