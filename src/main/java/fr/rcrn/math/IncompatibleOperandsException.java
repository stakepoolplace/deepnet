package fr.rcrn.math;

/** Opérandes de genres ou d'unités incompatibles, ou résultat hors domaine (par ex. une heure négative). */
public class IncompatibleOperandsException extends RuntimeException {
    public IncompatibleOperandsException(String message) { super(message); }
}
