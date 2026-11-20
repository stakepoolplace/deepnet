package fr.rcrn.skill;

import fr.rcrn.math.TypedValue;

/** Résultat d'une compétence : valeur typée, ou échec explicite (opérandes incompatibles, compétence inapplicable...). */
public record SkillResult(boolean success, TypedValue value, String error) {
    public static SkillResult ok(TypedValue v) { return new SkillResult(true, v, null); }
    public static SkillResult failure(String why) { return new SkillResult(false, null, why); }
}
