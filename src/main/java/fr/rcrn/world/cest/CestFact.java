package fr.rcrn.world.cest;

import fr.rcrn.math.TypedValue;

import java.util.List;

/** Fait à 4 emplacements [sujet, prédicat, valeur, unité] + sa valeur typée (null pour un fait sans valeur calculable). */
public final class CestFact {
    public final String subject, predicate, valueConcept, unitConcept;
    public final TypedValue value;

    public CestFact(String subject, String predicate, String valueConcept, String unitConcept, TypedValue value) {
        this.subject = subject; this.predicate = predicate; this.valueConcept = valueConcept; this.unitConcept = unitConcept; this.value = value;
    }

    public List<String> slots() { return List.of(subject, predicate, valueConcept, unitConcept); }

    @Override public String toString() { return subject + " " + predicate + " " + valueConcept + " " + unitConcept; }
}
