package fr.rcrn.cogloop.state;

/** Vérificateur d'une proposition contre l'état (lecture seule). */
public interface Verifier {
    Verification verify(Proposition p, CognitiveState state);
}
