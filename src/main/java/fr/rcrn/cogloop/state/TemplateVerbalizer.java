package fr.rcrn.cogloop.state;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Verbalisateur à gabarits, déterministe. Les faits contestés sont signalés dans le texte mais ne sont pas des affirmations. */
public final class TemplateVerbalizer implements Verbalizer {
    private final Map<String, String> verbs;

    public TemplateVerbalizer(Map<String, String> predicateVerbs) { this.verbs = predicateVerbs; }

    public String phrase(Proposition p) {
        String v = verbs.get(p.predicate());
        return v == null ? p.predicate() + " de " + p.subject() + " : " + p.object() : p.subject() + " " + v + " " + p.object();
    }

    @Override
    public Utterance verbalize(StateSelection s) {
        StringBuilder sb = new StringBuilder();
        List<Proposition> claims = new ArrayList<>();
        if (s.goal() != null) sb.append("Objectif actif : ").append(s.goal().verb()).append(' ').append(s.goal().target()).append(". ");
        if (!s.constraints().isEmpty()) {
            sb.append("Contraintes :");
            for (ConstraintSpec c : s.constraints()) sb.append(' ').append(c.key());
            sb.append(". ");
        }
        for (FactItem f : s.facts()) {
            if (f.contested()) { sb.append("Contesté : ").append(f.proposition().subject()).append(' ').append(f.proposition().predicate()).append(". "); continue; }
            sb.append("Je constate que ").append(phrase(f.proposition())).append(". ");
            claims.add(f.proposition());
        }
        for (HypothesisItem h : s.hypotheses()) {
            sb.append("Je suppose que ").append(phrase(h.proposition())).append(". ");
            claims.add(h.proposition());
        }
        return new Utterance(sb.toString().trim(), claims);
    }
}
