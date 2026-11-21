package fr.rcrn.cogloop.state;

import java.util.ArrayList;
import java.util.List;

/**
 * Verbalisateur adossé à un LLM. Le prompt est construit UNIQUEMENT depuis la sélection (jamais l'historique brut).
 * Les affirmations sont extraites des lignes « CLAIM sujet|prédicat|objet » de la réponse.
 */
public final class LlmVerbalizer implements Verbalizer {
    private final LlmClient client;
    public String lastPrompt;

    public LlmVerbalizer(LlmClient client) { this.client = client; }

    public static String prompt(StateSelection s) {
        StringBuilder sb = new StringBuilder("Décris l'état suivant. Réponds par des lignes CLAIM sujet|prédicat|objet.\n");
        if (s.goal() != null) sb.append("GOAL ").append(s.goal().id()).append('\n');
        for (ConstraintSpec c : s.constraints()) sb.append("CONSTRAINT ").append(c.id()).append('\n');
        for (FactItem f : s.facts()) {
            if (f.contested()) { sb.append("CONTESTED ").append(f.proposition().key()).append('\n'); continue; }
            sb.append("FACT ").append(f.proposition().subject()).append('|').append(f.proposition().predicate()).append('|').append(f.proposition().object()).append('\n');
        }
        for (HypothesisItem h : s.hypotheses())
            sb.append("HYP ").append(h.proposition().subject()).append('|').append(h.proposition().predicate()).append('|').append(h.proposition().object()).append('\n');
        return sb.toString();
    }

    @Override
    public Utterance verbalize(StateSelection s) {
        lastPrompt = prompt(s);
        String out = client.complete(lastPrompt);
        List<Proposition> claims = new ArrayList<>();
        for (String line : out.split("\n")) {
            if (!line.startsWith("CLAIM ")) continue;
            String[] p = line.substring(6).trim().split("\\|", -1);
            if (p.length == 3 && !p[0].isBlank() && !p[1].isBlank() && !p[2].isBlank()) claims.add(new Proposition(p[0], p[1], p[2]));
        }
        return new Utterance(out.trim(), claims);
    }
}
