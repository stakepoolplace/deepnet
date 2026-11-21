package fr.rcrn.cogloop.state;

/** Objectif : identifiant canonique (stable à la paraphrase), verbe canonique, cible. */
public record GoalSpec(String id, String verb, String target) {
    public static GoalSpec of(String verb, String target) { return new GoalSpec(verb + ":" + target, verb, target); }
}
