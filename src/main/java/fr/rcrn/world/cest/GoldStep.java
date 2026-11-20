package fr.rcrn.world.cest;

import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;

/**
 * Pas de référence (politique de l'oracle) : compétence, opération, opérandes et résultat attendu.
 * Références : >= 0 = fait n°i ; NULL_REF = aucun opérande ; <= -2 = résultat n°(-2 - ref) déjà produit dans l'épisode.
 */
public final class GoldStep {
    public static final int NULL_REF = -1;
    public final String skill;
    public final Operation op;
    public final int a, b;
    public final TypedValue result;

    public GoldStep(String skill, Operation op, int a, int b, TypedValue result) {
        this.skill = skill; this.op = op; this.a = a; this.b = b; this.result = result;
    }

    public static int resultRef(int k) { return -2 - k; }
    public static boolean isResult(int ref) { return ref <= -2; }
    public static int resultIndex(int ref) { return -2 - ref; }
}
