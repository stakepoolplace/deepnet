package fr.rcrn.cogloop.state;

import java.util.List;

/**
 * Vérificateur exact contre les FAITS observés (aucun apprentissage).
 * VERIFIED : un fait actif porte exactement cette proposition (et la clé n'est pas contestée sans elle).
 * REFUTED : la clé a une ou des valeurs observées, aucune ne correspond (prédicat fonctionnel).
 * UNVERIFIABLE : aucune observation pour la clé, ou clé contestée contenant la valeur.
 */
public final class FactVerifier implements Verifier {
    @Override
    public Verification verify(Proposition p, CognitiveState state) {
        CognitiveState.Lookup l = state.lookup(p.subject(), p.predicate());
        if (l.kind() == CognitiveState.LookupKind.ABSENT)
            return new Verification(VerificationState.UNVERIFIABLE, List.of(), "aucun fait observé pour la clé");
        List<String> matching = l.candidates().stream().filter(c -> c.object().equals(p.object())).map(CognitiveState.Candidate::conceptId).toList();
        if (l.kind() == CognitiveState.LookupKind.CONFLICT) {
            if (matching.isEmpty()) return new Verification(VerificationState.REFUTED, l.candidates().stream().map(CognitiveState.Candidate::conceptId).toList(), "aucune des valeurs contestées");
            return new Verification(VerificationState.UNVERIFIABLE, matching, "clé contestée");
        }
        if (!matching.isEmpty()) return new Verification(VerificationState.VERIFIED, matching, "confirmé par un fait observé");
        if (state.isFunctional(p.predicate()))
            return new Verification(VerificationState.REFUTED, l.candidates().stream().map(CognitiveState.Candidate::conceptId).toList(), "valeur observée différente");
        return new Verification(VerificationState.UNVERIFIABLE, List.of(), "prédicat non fonctionnel : absence ne réfute pas");
    }
}
