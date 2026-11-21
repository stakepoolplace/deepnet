package fr.rcrn.cogloop.state;

/** Politique de sélection (déterministe ici ; une politique apprise viendra au MVP 2). */
public interface Selector {
    StateSelection select(CognitiveState state);
}
