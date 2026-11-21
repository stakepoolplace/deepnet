package fr.rcrn.cogloop.ctrl;

import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;
import fr.rcrn.skill.CognitiveSkill;
import fr.rcrn.skill.SkillResult;

/** Competence « operation de controle » : simple etiquette enregistree dans le SkillRegistry (l'execution est faite par le controleur). */
final class OpSkill implements CognitiveSkill {
    private final String id;
    OpSkill(String id) { this.id = id; }
    @Override public String id() { return id; }
    @Override public boolean supports(Operation op) { return false; }
    @Override public SkillResult execute(Operation op, TypedValue a, TypedValue b) { throw new UnsupportedOperationException("operation de controle : " + id); }
}
