package fr.rcrn.cogloop.state;

/**
 * Interface linguistique : reçoit une SÉLECTION de l'état (pas l'historique textuel) et produit une phrase.
 * La phrase ne devient PAS un fait : voir {@link CognitiveState#ingestVerbalization}.
 */
public interface Verbalizer {
    Utterance verbalize(StateSelection selection);
}
