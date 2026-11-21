package fr.rcrn.cogloop.state;

import java.util.List;

/**
 * SÉLECTION de l'état présentée à un {@link Verbalizer} : jamais le texte brut de l'historique.
 * Les faits contestés sont signalés ({@link FactItem#contested}).
 */
public record StateSelection(GoalSpec goal, List<ConstraintSpec> constraints, List<FactItem> facts, List<HypothesisItem> hypotheses) {
    public StateSelection {
        constraints = List.copyOf(constraints);
        facts = List.copyOf(facts);
        hypotheses = List.copyOf(hypotheses);
    }
}
