package fr.rcrn.skill;

import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;

/**
 * Compétence cognitive = capacité de TRANSFORMATION (distincte d'un concept, qui est une connaissance, et d'un contexte, qui est
 * une organisation temporaire des concepts). L'enregistrement de nouvelles compétences est prévu ; apprendre automatiquement une
 * compétence entièrement nouvelle n'est PAS revendiqué par ce MVP.
 */
public interface CognitiveSkill {
    String id();

    /** Opérations que cette compétence sait exécuter. */
    boolean supports(Operation op);

    SkillResult execute(Operation op, TypedValue a, TypedValue b);
}
