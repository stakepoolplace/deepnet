package fr.rcrn.cogloop.state.experiment;

import fr.rcrn.cogloop.state.Proposition;

import java.util.Set;

/** Interface commune aux bras comparés (état structuré / contrôles textuels). */
public interface MemorySystem {
    enum Kind { ABSENT, VALUE, CONFLICT }

    record Answer(Kind kind, String value, Set<String> sources) { }

    String name();
    void feed(EpisodeEvent event);
    Answer lookup(String subject, String predicate);
    /** Identifiant canonique du but actif, ou null. */
    String activeGoal();
    /** Contraintes actives (« genre:clé »). */
    Set<String> constraints();
    /** Le système tient-il cette proposition pour un FAIT établi ? */
    boolean isEstablishedFact(Proposition p);
}
