package fr.rcrn.context;

/** Transition de la pile de contextes : empiler (PUSH), dépiler (POP) ou maintenir (KEEP) ; `gate` = activation de la proposition. */
public record ContextTransition(Type type, String from, String to, int step, double gate) {
    public enum Type { PUSH, POP, KEEP }
}
