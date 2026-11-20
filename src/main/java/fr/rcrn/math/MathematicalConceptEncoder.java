package fr.rcrn.math;

import fr.rcrn.world.cest.CestVocabulary;

import java.util.List;

/** Traduit une valeur typée en concepts élémentaires (pour réifier un résultat) ; refuse les valeurs hors du vocabulaire. */
public final class MathematicalConceptEncoder {
    private MathematicalConceptEncoder() { }

    /** [RESULTAT, HAS_VALUE, valeur, unité] : le résultat devient une proposition comme n'importe quel fait. */
    public static List<String> resultSlots(TypedValue v) {
        if (v.kind() == ValueKind.BOOLEAN) return List.of("RESULTAT", CestVocabulary.HAS_VALUE, v.number() == 1 ? "BOOL_TRUE" : "BOOL_FALSE", "UNIT_NONE");
        if (v.number() < 0 || v.number() > CestVocabulary.MAX_NUM) throw new IncompatibleOperandsException("valeur hors vocabulaire : " + v.number());
        return List.of("RESULTAT", CestVocabulary.HAS_VALUE, CestVocabulary.num(v.number()), CestVocabulary.unitConcept(v.unit()));
    }
}
