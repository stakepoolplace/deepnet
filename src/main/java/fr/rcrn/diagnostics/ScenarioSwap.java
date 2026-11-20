package fr.rcrn.diagnostics;

import fr.rcrn.world.cest.*;

import java.util.*;

/**
 * Interventions CONTRÔLÉES sur des épisodes (diagnostic) : on remplace UN facteur à la fois (objectif, domaine, sujets, prédicat de base,
 * unités) par son équivalent de l'autre domaine, en gardant les valeurs typées, la structure relationnelle et la trace de référence.
 * Ce n'est pas une règle du modèle : l'outil sert uniquement à MESURER quels facteurs de surface commandent le comportement appris.
 */
public final class ScenarioSwap {
    private ScenarioSwap() { }

    public static final Set<String> FACTORS = new LinkedHashSet<>(List.of("GOAL", "DOMAIN", "SUBJ", "PRED", "UNIT"));
    private static final List<String> PHYS_SUBJECTS = List.of("STOCK_BOITES", "STOCK_LIVRES", "STOCK_POMMES");   // tous en OBJETS : cohérent avec UNIT -> OBJETS

    public static boolean isModifier(CestFact f) {
        return CestVocabulary.RELATION_WORDS.contains(f.predicate) || CestVocabulary.OPERATOR_WORDS.contains(f.predicate);
    }

    private static CestScenario copy(CestScenario s, String domain, String goal, String goalSubject, List<CestFact> facts) {
        CestScenario n = new CestScenario(s.family, domain, goal, goalSubject);
        n.facts.addAll(facts);
        n.follows.addAll(s.follows);
        n.gold.addAll(s.gold);
        n.answer = s.answer;
        n.answerFact = s.answerFact;
        n.depth = s.depth;
        n.conventionOp = s.conventionOp;
        n.explicitOperatorGiven = s.explicitOperatorGiven;
        return n;
    }

    /** @param toPhys true : temporel -> physique ; false : physique -> temporel */
    public static CestScenario swap(CestScenario s, Set<String> factors, boolean toPhys) {
        Map<String, String> subj = new HashMap<>();
        int base = 0, mods = 0;
        List<CestFact> nf = new ArrayList<>();
        for (CestFact f : s.facts) {
            boolean mod = isModifier(f);
            String sub = f.subject, pred = f.predicate, unit = f.unitConcept;
            if (factors.contains("SUBJ")) {
                if (toPhys) {
                    if (mod) sub = "AJUSTEMENT";
                    else { if (!subj.containsKey(f.subject)) subj.put(f.subject, PHYS_SUBJECTS.get(subj.size() % PHYS_SUBJECTS.size())); sub = subj.get(f.subject); }
                } else {
                    if (mod) sub = CestVocabulary.ROLES_TRAIN.get(mods++ % CestVocabulary.ROLES_TRAIN.size());
                    else { if (!subj.containsKey(f.subject)) subj.put(f.subject, CestVocabulary.EVENTS_TRAIN.get(subj.size() % CestVocabulary.EVENTS_TRAIN.size())); sub = subj.get(f.subject); }
                }
            }
            if (factors.contains("PRED") && !mod) {
                if (toPhys && pred.equals(CestVocabulary.AT_TIME)) pred = CestVocabulary.HAS_VALUE;
                if (!toPhys && pred.equals(CestVocabulary.HAS_VALUE)) pred = CestVocabulary.AT_TIME;
            }
            if (factors.contains("UNIT") && !unit.equals("UNIT_NONE")) {
                if (toPhys) unit = "UNIT_OBJETS";
                else unit = mod ? "UNIT_HEURES" : "UNIT_HEURE_ABS";
            }
            nf.add(new CestFact(sub, pred, f.valueConcept, unit, f.value));
        }
        String domain = s.domain, goal = s.goalConcept, gs = s.goalSubject;
        if (factors.contains("DOMAIN")) domain = toPhys ? "GESTION_STOCK" : "ORGANISER_VOYAGE";
        if (factors.contains("GOAL")) {
            if (toPhys && goal.equals("GOAL_ARRIVAL_TIME")) goal = "GOAL_COMPUTE";
            if (!toPhys && goal.equals("GOAL_COMPUTE")) goal = "GOAL_ARRIVAL_TIME";
        }
        if (factors.contains("SUBJ") && subj.containsKey(gs)) gs = subj.get(gs);
        return copy(s, domain, goal, gs, nf);
    }

    public static List<CestScenario> swapAll(List<CestScenario> in, Set<String> factors, boolean toPhys) {
        List<CestScenario> out = new ArrayList<>();
        for (CestScenario s : in) out.add(swap(s, factors, toPhys));
        return out;
    }

    /** Occlusion d'un emplacement (0 sujet, 1 prédicat, 2 valeur, 3 unité) des faits « modificateur » ou « base » par le jeton neutre {@code <EMPTY>}. */
    public static CestScenario occlude(CestScenario s, boolean modifierFacts, int slot) {
        List<CestFact> nf = new ArrayList<>();
        String e = fr.rcrn.concept.ConceptEncoder.EMPTY;
        for (CestFact f : s.facts) {
            if (isModifier(f) != modifierFacts) { nf.add(f); continue; }
            nf.add(new CestFact(slot == 0 ? e : f.subject, slot == 1 ? e : f.predicate, slot == 2 ? e : f.valueConcept, slot == 3 ? e : f.unitConcept, f.value));
        }
        return copy(s, s.domain, s.goalConcept, s.goalSubject, nf);
    }

    public static List<CestScenario> occludeAll(List<CestScenario> in, boolean modifierFacts, int slot) {
        List<CestScenario> out = new ArrayList<>();
        for (CestScenario s : in) out.add(occlude(s, modifierFacts, slot));
        return out;
    }
}
