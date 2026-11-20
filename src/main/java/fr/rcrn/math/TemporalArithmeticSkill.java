package fr.rcrn.math;

import fr.rcrn.skill.SkillResult;

import java.util.Set;

/** Spécialisation temporelle : exige au moins un opérande de genre ABSOLUTE_TIME ou DURATION (sinon : compétence inapplicable). */
public final class TemporalArithmeticSkill extends MathematicalReasoningSkill {
    public TemporalArithmeticSkill() { super("TEMPORAL_ARITHMETIC", Set.of(Operation.ADD, Operation.SUB)); }

    private static boolean temporal(TypedValue v) { return v != null && (v.kind() == ValueKind.ABSOLUTE_TIME || v.kind() == ValueKind.DURATION); }

    @Override
    public SkillResult execute(Operation op, TypedValue a, TypedValue b) {
        if (!temporal(a) && !temporal(b)) return SkillResult.failure("TEMPORAL_ARITHMETIC : aucun opérande temporel");
        return super.execute(op, a, b);
    }
}
