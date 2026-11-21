package fr.rcrn.cogloop.state;

/** Contrainte (ex. ressource disponible) : genre + clé. Une ressource retirée = contrainte retirée. */
public record ConstraintSpec(String kind, String key) {
    public String id() { return kind + ":" + key; }
}
