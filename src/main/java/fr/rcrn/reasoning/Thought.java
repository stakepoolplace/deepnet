package fr.rcrn.reasoning;

/**
 * Une pensée produite par un cycle de raisonnement : composition de deux concepts en un nouveau concept réifié.
 * Ne contient AUCUN texte : seulement des identifiants de concepts et une lecture numérique de la valeur.
 */
public record Thought(int step, String timeOperandId, String durationOperandId, boolean subtract, String newConceptId,
                      int decodedValue, double pointerConfidence, double plausibility, boolean reusedDerivedConcept) { }
