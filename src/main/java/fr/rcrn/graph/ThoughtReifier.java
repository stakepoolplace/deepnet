package fr.rcrn.graph;

import fr.rcrn.concept.*;
import fr.rcrn.neural.Linear;
import fr.rcrn.neural.ad.*;

import java.util.Random;

/**
 * Transforme une proposition candidate en NOUVEAU CONCEPT manipulable. L'embedding du concept est CALCULÉ par une
 * couche apprise (aucun paramètre n'est créé ni modifié à l'inférence) ; les dépendances sont conservées par des
 * arêtes DERIVED_FROM vers chaque composant.
 */
public final class ThoughtReifier {
    private final Linear projection;

    public ThoughtReifier(ParamStore ps, int d, Random rnd) {
        this.projection = new Linear(ps, "reify", d, d, rnd);
    }

    /** Embedding du concept réifié (calcul pur, sans effet sur le graphe) : sert aussi à comparer des candidats. */
    public Mat project(ConceptComposer.Composed proposition) {
        return Ops.tanh(projection.forward(proposition.embedding));
    }

    public Concept reify(ConceptGraph graph, ConceptComposer.Composed proposition, ConceptType type, String name,
                         String operation, int step, EpistemicStatus status, double confidence) {
        return commit(graph, proposition, project(proposition), type, name, operation, step, status, confidence);
    }

    /** Insère dans le graphe un concept dont l'embedding a déjà été calculé par {@link #project}. */
    public Concept commit(ConceptGraph graph, ConceptComposer.Composed proposition, Mat emb, ConceptType type, String name,
                          String operation, int step, EpistemicStatus status, double confidence) {
        for (String id : proposition.componentIds)
            if (!graph.contains(id)) throw new IllegalArgumentException("composant absent du graphe : " + id);
        Concept c = new Concept(graph.freshId(), name, type, status, emb);
        c.confidence = confidence;
        c.components.addAll(proposition.componentIds);
        c.provenance = new Provenance(operation, new java.util.ArrayList<>(proposition.componentIds), step);
        int depth = 0;
        for (String id : proposition.componentIds) depth = Math.max(depth, graph.get(id).depth);
        c.depth = depth + 1;
        graph.add(c);
        for (String id : proposition.componentIds) graph.relate(c.id, id, RelationType.DERIVED_FROM);
        return c;
    }
}
