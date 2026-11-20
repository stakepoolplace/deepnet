package fr.rcrn.evaluation.baseline;

import fr.rcrn.concept.VocabEntry;
import fr.rcrn.world.TemporalScenario;
import fr.rcrn.world.WorldVocabulary;

import java.util.*;

/**
 * Sérialisation textuelle d'un scénario temporel pour le Transformer séquentiel (baseline A). L'information est la même
 * que pour RCRN : faits requis dans l'ordre de la chaîne (marqués), distracteurs (marqués), direction (jeton d'objectif).
 */
public final class TemporalTokens {
    public static final String SEP = "<SEP>", END = "<END>", REQ = "<REQ>", NOREQ = "<NOREQ>";
    public final List<String> vocab = new ArrayList<>();
    private final Map<String, Integer> index = new HashMap<>();
    public static final int MAX_LEN = 48;

    public TemporalTokens() {
        for (String s : new String[] { SEP, END, REQ, NOREQ }) add(s);
        for (VocabEntry e : WorldVocabulary.entries()) add(e.name());
    }

    private void add(String s) {
        if (index.containsKey(s)) return;
        index.put(s, vocab.size());
        vocab.add(s);
    }

    public int id(String s) { return index.get(s); }
    public int size() { return vocab.size(); }

    /** Entrée : objectif, événement, domaine, fait d'ancrage, faits requis (ordre de la chaîne) puis distracteurs, SEP. */
    public int[] input(TemporalScenario s) {
        List<Integer> t = new ArrayList<>();
        t.add(id(s.goalConcept())); t.add(id(s.anchorEvent)); t.add(id(s.domain));
        t.add(id(WorldVocabulary.AT_TIME)); t.add(id(WorldVocabulary.hour(s.anchorHour)));
        for (TemporalScenario.DurationFact f : s.requiredInChainOrder()) { t.add(id(REQ)); t.add(id(f.role)); t.add(id(WorldVocabulary.dur(f.duration))); }
        for (TemporalScenario.DurationFact f : s.facts) if (!f.required) { t.add(id(NOREQ)); t.add(id(f.role)); t.add(id(WorldVocabulary.dur(f.duration))); }
        t.add(id(SEP));
        return t.stream().mapToInt(Integer::intValue).toArray();
    }

    /** Cibles : heures intermédiaires (chaîne de pensée verbalisée) ou réponse seule, puis END. */
    public int[] targets(TemporalScenario s, boolean chainOfThought) {
        List<Integer> t = new ArrayList<>();
        if (chainOfThought) for (TemporalScenario.GoldStep g : s.gold) t.add(id(WorldVocabulary.hour(g.resultHour)));
        else t.add(id(WorldVocabulary.hour(s.answer())));
        t.add(id(END));
        return t.stream().mapToInt(Integer::intValue).toArray();
    }

    public int[] full(TemporalScenario s, boolean cot) {
        int[] in = input(s), tg = targets(s, cot);
        int[] out = new int[in.length + tg.length];
        System.arraycopy(in, 0, out, 0, in.length);
        System.arraycopy(tg, 0, out, in.length, tg.length);
        return out;
    }

    /** Réponse lue dans les jetons générés : dernière heure avant END (chaîne de pensée) ou première heure (direct). */
    public int answer(List<Integer> generated, boolean cot) {
        Integer last = null;
        for (int g : generated) {
            String name = vocab.get(g);
            if (name.startsWith("HOUR_")) { int h = Integer.parseInt(name.substring(5)); if (!cot) return h; last = h; }
        }
        return last == null ? -1 : last;
    }
}
