package fr.rcrn.cogloop.state;

/** Fait structuré [sujet, prédicat, objet/valeur]. */
public record Proposition(String subject, String predicate, String object) {
    public Proposition {
        if (subject == null || predicate == null || object == null) throw new IllegalArgumentException("proposition incomplète");
    }
    /** Clé (sujet, prédicat). */
    public String key() { return subject + "|" + predicate; }
    public String name() { return subject + " " + predicate + " " + object; }
}
