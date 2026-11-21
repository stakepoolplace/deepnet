package fr.rcrn.cogloop.state;

/** Entrée minimale : fait structuré (peut être null pour un texte sans contenu factuel) + identifiant de source + texte éventuel. */
public record Observation(Proposition fact, String sourceId, String text) { }
