package fr.rcrn.concept;

import java.util.List;

/** Origine d'un concept dérivé : opération, concepts sources et cycle de raisonnement. */
public record Provenance(String operation, List<String> sources, int step) { }
