package fr.rcrn.skill;

import fr.rcrn.math.IncompatibleOperandsException;
import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;

/**
 * Exécute une compétence DÉJÀ choisie par le réseau. Il ne choisit jamais la stratégie : il vérifie seulement que la compétence
 * sait faire l'opération demandée et que les types sont compatibles (sinon : échec explicite, jamais un résultat inventé).
 */
public final class SkillExecutor {
    private SkillExecutor() { }

    public static SkillResult run(CognitiveSkill skill, Operation op, TypedValue a, TypedValue b) {
        if (skill == null) return SkillResult.failure("aucune compétence applicable");
        if (!skill.supports(op)) return SkillResult.failure("la compétence " + skill.id() + " ne supporte pas " + op);
        try {
            return skill.execute(op, a, b);
        } catch (IncompatibleOperandsException e) {
            return SkillResult.failure(e.getMessage());
        }
    }
}
