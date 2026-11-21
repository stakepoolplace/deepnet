package fr.rcrn.cogloop.env;

import java.util.Map;

/**
 * Interface commune des agents/controles. Protocole : begin(enonce) puis, tant que l'episode n'est pas termine, act(obs) -> UNE action.
 * START/ABORT s'appliquent instantanement et laissent le temps inchange (nouvelle observation avec l'accuse) ; WAIT avance d'un tick
 * (nouvelle observation avec les evenements du tick suivant). Une action rejetee n'a aucun effet (evenement ACTION_REJECTED).
 */
public interface Agent {
    String name();
    void begin(Statement statement, long seed);
    Action act(Observation obs);
    /** Evaluations de l'executeur consommees (0 pour les agents sans recherche). */
    default long evaluations() { return 0; }
    default Map<String, Object> diagnostics() { return Map.of(); }
}
