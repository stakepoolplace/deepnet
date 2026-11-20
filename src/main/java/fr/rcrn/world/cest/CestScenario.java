package fr.rcrn.world.cest;

import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;

import java.util.ArrayList;
import java.util.List;

/** Un épisode de raisonnement : faits, objectif, structure relationnelle observable et trace de référence. */
public final class CestScenario {
    public final String family, domain, goalConcept, goalSubject;
    public final List<CestFact> facts = new ArrayList<>();
    /** Arêtes de séquence : {suivant, précédent} (le fait « suivant » vient après le fait « précédent »). */
    public final List<int[]> follows = new ArrayList<>();
    /** Relations TRANSVERSALES entre faits {i, j} : latérales, sans valeur de séquence ni lien avec l'objectif (bruit relationnel). */
    public final List<int[]> cross = new ArrayList<>();
    public final List<GoldStep> gold = new ArrayList<>();
    /** Réponse attendue : valeur typée (calcul) ou, pour une recherche, indice du fait à désigner (answerFact >= 0). */
    public TypedValue answer;
    public int answerFact = -1;
    /** Opération de convention de session (épisodes de convention) ; null sinon. */
    public Operation conventionOp;
    public boolean explicitOperatorGiven;
    public int depth = 0;
    /** DIAGNOSTIC (vide par défaut) : indices de faits recevant une arête ABOUT depuis l'objectif en plus de ceux dont le sujet est celui de l'objectif. */
    public final java.util.Set<Integer> diagAbout = new java.util.HashSet<>();

    public CestScenario(String family, String domain, String goalConcept, String goalSubject) {
        this.family = family; this.domain = domain; this.goalConcept = goalConcept; this.goalSubject = goalSubject;
    }

    public int steps() { return gold.size(); }
}
