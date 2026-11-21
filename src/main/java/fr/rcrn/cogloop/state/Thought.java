package fr.rcrn.cogloop.state;

import java.util.List;

/**
 * Une PENSÉE est un événement structuré : proposition, sources, résultat, état de vérification.
 * Immuable : une vérification produit une nouvelle valeur (voir {@link #withVerification}).
 */
public record Thought(String id, ThoughtKind kind, Proposition proposition, List<String> sourceIds, String result,
                      VerificationState verification, int step, String conceptId) {
    public Thought {
        sourceIds = List.copyOf(sourceIds);
    }
    public Thought withVerification(VerificationState v, String newResult) {
        return new Thought(id, kind, proposition, sourceIds, newResult, v, step, conceptId);
    }
}
