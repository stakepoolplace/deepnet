package fr.rcrn.cogloop.state;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/** Sélecteurs déterministes (contrôle non appris). */
public final class Selectors {
    private Selectors() { }

    /**
     * Objectif actif + contraintes actives + au plus maxFacts faits : d'abord ceux dont le sujet est la cible de
     * l'objectif, puis les plus récents ; + au plus maxHyp hypothèses non réfutées les plus récentes.
     */
    public static Selector goalRelevant(int maxFacts, int maxHyp) {
        return state -> {
            GoalSpec g = state.activeGoal();
            List<FactItem> facts = new ArrayList<>(state.facts());
            facts.sort(Comparator.comparing((FactItem f) -> g == null || !f.proposition().subject().equals(g.target()))
                    .thenComparing(Comparator.comparingInt(FactItem::step).reversed())
                    .thenComparing(f -> f.proposition().name()));
            if (facts.size() > maxFacts) facts = facts.subList(0, maxFacts);
            List<HypothesisItem> hyps = new ArrayList<>();
            List<HypothesisItem> all = state.hypotheses();
            for (int i = all.size() - 1; i >= 0 && hyps.size() < maxHyp; i--)
                if (all.get(i).verification() != VerificationState.REFUTED) hyps.add(all.get(i));
            return new StateSelection(g, state.constraintSpecs(), facts, hyps);
        };
    }
}
