package fr.rcrn.cogloop.state.baseline;

import fr.rcrn.cogloop.state.*;
import fr.rcrn.cogloop.state.experiment.Lexicon;

import java.util.*;
import java.util.regex.*;

/**
 * Extracteur par motifs (contrôle textuel). IL NE CONNAÎT QUE LES FORMES A (verbes A, formes de phrase A, verbes
 * d'objectif canoniques) : jamais les paraphrases B.
 * PATTERN : motifs de phrase stricts pour tout. LEXICAL : faits extraits SANS forme de phrase (un sujet « mot_n », une
 * valeur du vocabulaire fermé du monde → prédicat, éventuellement une source) ; buts/contraintes comme PATTERN.
 */
public final class PatternExtractor {
    public enum Mode { PATTERN, LEXICAL }

    public sealed interface Item permits FactItem, GoalSet, GoalPush, GoalPop, ConAdd, ConRemove { }
    public record FactItem(Proposition proposition, String source) implements Item { }
    public record GoalSet(GoalSpec goal) implements Item { }
    public record GoalPush(GoalSpec goal) implements Item { }
    public record GoalPop() implements Item { }
    public record ConAdd(ConstraintSpec constraint) implements Item { }
    public record ConRemove(ConstraintSpec constraint) implements Item { }

    public record Parsed(boolean agent, List<Item> items) { }

    private final Mode mode;
    private final Map<String, String> verbToPredicate = new LinkedHashMap<>();
    private final Pattern pa1, pa2, pa3, pa0, goalSet1, goalSet2, goalPush, pop, conAdd, conRemove;
    private static final Pattern SUBJ = Pattern.compile("\\b[a-z]+_\\d+\\b"), SRCP = Pattern.compile("\\bS\\d+\\b"), WORD = Pattern.compile("\\w+");
    private static final Map<String, String> VALUE_TO_PRED = Lexicon.valueToPredicate();

    public PatternExtractor(Mode mode) {
        this.mode = mode;
        for (String p : Lexicon.PREDICATES) verbToPredicate.put(Lexicon.VERB_A.get(p), p);
        StringBuilder alt = new StringBuilder();
        for (String v : verbToPredicate.keySet()) alt.append(alt.length() > 0 ? "|" : "").append(Pattern.quote(v));
        String V = "(" + alt + ")";
        pa1 = Pattern.compile("^(S\\d+) indique que (\\w+) " + V + " (\\w+)\\.$");
        pa2 = Pattern.compile("^(\\w+) " + V + " (\\w+) \\(source (S\\d+)\\)\\.$");
        pa3 = Pattern.compile("^Relevé (S\\d+) : (\\w+) / (\\w+) / (\\w+)\\.$");
        pa0 = Pattern.compile("(\\w+) " + V + " (\\w+)");
        String G = "(" + String.join("|", Lexicon.GOAL_VERBS) + ")";
        goalSet1 = Pattern.compile("^Objectif : " + G + " (\\w+)\\.$");
        goalSet2 = Pattern.compile("^Nouvel objectif — " + G + " (\\w+)\\.$");
        goalPush = Pattern.compile("^Interruption : traiter d'abord " + G + " (\\w+)\\.$");
        pop = Pattern.compile("^Retour à la tâche précédente\\.$");
        conAdd = Pattern.compile("^Ressource (R\\d+) disponible\\.$");
        conRemove = Pattern.compile("^Ressource (R\\d+) retirée\\.$");
    }

    public Parsed parse(String line) {
        boolean agent = line.startsWith("[agent] ");
        String body = line.replaceFirst("^\\[(obs|agent)\\] ", "");
        List<Item> out = new ArrayList<>();
        Matcher m;
        if ((m = goalSet1.matcher(body)).matches() || (m = goalSet2.matcher(body)).matches()) { out.add(new GoalSet(GoalSpec.of(m.group(1), m.group(2)))); return new Parsed(agent, out); }
        if ((m = goalPush.matcher(body)).matches()) { out.add(new GoalPush(GoalSpec.of(m.group(1), m.group(2)))); return new Parsed(agent, out); }
        if (pop.matcher(body).matches()) { out.add(new GoalPop()); return new Parsed(agent, out); }
        if ((m = conAdd.matcher(body)).matches()) { out.add(new ConAdd(new ConstraintSpec("ressource", m.group(1)))); return new Parsed(agent, out); }
        if ((m = conRemove.matcher(body)).matches()) { out.add(new ConRemove(new ConstraintSpec("ressource", m.group(1)))); return new Parsed(agent, out); }
        if (mode == Mode.LEXICAL) { lexical(body, out); return new Parsed(agent, out); }
        if ((m = pa1.matcher(body)).matches()) { out.add(new FactItem(new Proposition(m.group(2), verbToPredicate.get(m.group(3)), m.group(4)), m.group(1))); return new Parsed(agent, out); }
        if ((m = pa2.matcher(body)).matches()) { out.add(new FactItem(new Proposition(m.group(1), verbToPredicate.get(m.group(2)), m.group(3)), m.group(4))); return new Parsed(agent, out); }
        if ((m = pa3.matcher(body)).matches()) {
            if (Lexicon.PREDICATES.contains(m.group(3))) out.add(new FactItem(new Proposition(m.group(2), m.group(3), m.group(4)), m.group(1)));
            return new Parsed(agent, out);
        }
        m = pa0.matcher(body);
        while (m.find()) out.add(new FactItem(new Proposition(m.group(1), verbToPredicate.get(m.group(2)), m.group(3)), null));
        return new Parsed(agent, out);
    }

    private void lexical(String body, List<Item> out) {
        for (String seg : body.split(";")) {
            Set<String> subjects = new LinkedHashSet<>(), values = new LinkedHashSet<>();
            Matcher m = SUBJ.matcher(seg);
            while (m.find()) subjects.add(m.group());
            m = WORD.matcher(seg);
            while (m.find()) if (VALUE_TO_PRED.containsKey(m.group())) values.add(m.group());
            if (subjects.size() != 1 || values.size() != 1) continue;
            String v = values.iterator().next();
            m = SRCP.matcher(seg);
            out.add(new FactItem(new Proposition(subjects.iterator().next(), VALUE_TO_PRED.get(v), v), m.find() ? m.group() : null));
        }
    }
}
