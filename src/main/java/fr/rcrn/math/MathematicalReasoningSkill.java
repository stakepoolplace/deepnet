package fr.rcrn.math;

import fr.rcrn.skill.CognitiveSkill;
import fr.rcrn.skill.SkillResult;

import java.util.Set;

/** Compétence arithmétique générique : délègue à l'exécuteur déterministe pour les opérations qu'elle déclare. */
public class MathematicalReasoningSkill implements CognitiveSkill {
    private final String id;
    private final Set<Operation> ops;

    public MathematicalReasoningSkill(String id, Set<Operation> ops) { this.id = id; this.ops = ops; }

    public static MathematicalReasoningSkill arithmetic() { return new MathematicalReasoningSkill("ARITHMETIC", Set.of(Operation.ADD, Operation.SUB, Operation.MUL)); }
    public static MathematicalReasoningSkill comparison() { return new MathematicalReasoningSkill("COMPARISON", Set.of(Operation.CMP)); }
    public static MathematicalReasoningSkill conversion() { return new MathematicalReasoningSkill("CONVERSION", Set.of(Operation.CONV)); }

    @Override public String id() { return id; }
    @Override public boolean supports(Operation op) { return ops.contains(op); }

    @Override
    public SkillResult execute(Operation op, TypedValue a, TypedValue b) { return SkillResult.ok(ArithmeticExecutor.execute(op, a, b)); }
}
