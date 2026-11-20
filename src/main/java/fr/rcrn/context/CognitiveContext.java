package fr.rcrn.context;

import fr.rcrn.concept.EpistemicStatus;
import fr.rcrn.neural.ad.Mat;

import java.util.*;

/**
 * Contexte cognitif = CONCEPT du graphe (même mécanisme de composition/réification que n'importe quelle pensée), pas une valeur
 * d'énumération. Il conserve ses constituants, ses contextes parents (pas nécessairement un arbre), sa provenance et les
 * compétences qu'il a favorisées. Son existence en mémoire, son activation courante et son influence sur l'attention sont distinctes.
 */
public final class CognitiveContext {
    public final String conceptId;
    public final Mat embedding;
    public final List<String> constituents;
    public final List<String> parents;
    public final String provenance;
    public final Set<String> skillsActivated = new LinkedHashSet<>();
    public EpistemicStatus status;
    public double activation;
    public final int createdStep;
    public int uses;
    public long lastUsed;
    public boolean consolidated;

    public CognitiveContext(String conceptId, Mat embedding, List<String> constituents, List<String> parents, String provenance,
                            EpistemicStatus status, double activation, int createdStep) {
        this.conceptId = conceptId;
        this.embedding = embedding;
        this.constituents = List.copyOf(constituents);
        this.parents = List.copyOf(parents);
        this.provenance = provenance;
        this.status = status;
        this.activation = activation;
        this.createdStep = createdStep;
    }

    @Override public String toString() { return conceptId + "[" + constituents + ", activation=" + String.format("%.2f", activation) + "]"; }
}
