package fr.rcrn.cogloop.state.baseline;

import fr.rcrn.cogloop.state.*;
import fr.rcrn.cogloop.state.experiment.EpisodeEvent;
import fr.rcrn.cogloop.state.experiment.MemorySystem;

import java.util.*;

/**
 * Contrôle de référence : mémoire TEXTUELLE. Journal de lignes borné en caractères (fenêtre glissante ; 0 = illimité)
 * + extraction par motifs relancée sur la fenêtre. Aucun état persistant hors de la fenêtre.
 * ignoreAgentLines = variante « balisée » : les lignes de l'agent ne sont pas extraites (contrôle plus fort).
 * Règle : dernier mot gagne pour le but ; plusieurs valeurs distinctes pour une clé = CONFLIT.
 */
public final class TextMemory implements MemorySystem {
    private final String name;
    private final int maxChars;
    private final boolean ignoreAgentLines;
    private final PatternExtractor extractor;
    private final ArrayDeque<String> lines = new ArrayDeque<>();
    private int chars = 0;
    private boolean dirty = true;
    private Map<String, LinkedHashMap<String, LinkedHashSet<String>>> table;
    private List<String> goalStack;
    private Set<String> constraints;

    public TextMemory(String name, int maxChars, boolean ignoreAgentLines, PatternExtractor extractor) {
        this.name = name;
        this.maxChars = maxChars;
        this.ignoreAgentLines = ignoreAgentLines;
        this.extractor = extractor;
    }

    @Override public String name() { return name; }

    public int journalChars() { return chars; }

    @Override
    public void feed(EpisodeEvent e) {
        String line = e.surface();
        lines.addLast(line);
        chars += line.length() + 1;
        while (maxChars > 0 && chars > maxChars && !lines.isEmpty()) chars -= lines.removeFirst().length() + 1;
        dirty = true;
    }

    private void analyze() {
        if (!dirty) return;
        table = new LinkedHashMap<>();
        goalStack = new ArrayList<>();
        constraints = new TreeSet<>();
        for (String line : lines) {
            PatternExtractor.Parsed p = extractor.parse(line);
            if (p.agent() && ignoreAgentLines) continue;
            for (PatternExtractor.Item it : p.items()) {
                if (it instanceof PatternExtractor.FactItem f) {
                    table.computeIfAbsent(f.proposition().key(), k -> new LinkedHashMap<>())
                            .computeIfAbsent(f.proposition().object(), k -> new LinkedHashSet<>()).add(f.source() == null ? "?" : f.source());
                } else if (it instanceof PatternExtractor.GoalSet g) {
                    if (goalStack.isEmpty()) goalStack.add(g.goal().id()); else goalStack.set(goalStack.size() - 1, g.goal().id());
                } else if (it instanceof PatternExtractor.GoalPush g) goalStack.add(g.goal().id());
                else if (it instanceof PatternExtractor.GoalPop) { if (!goalStack.isEmpty()) goalStack.remove(goalStack.size() - 1); }
                else if (it instanceof PatternExtractor.ConAdd c) constraints.add(c.constraint().id());
                else if (it instanceof PatternExtractor.ConRemove c) constraints.remove(c.constraint().id());
            }
        }
        dirty = false;
    }

    @Override
    public Answer lookup(String subject, String predicate) {
        analyze();
        Map<String, LinkedHashSet<String>> objs = table.get(subject + "|" + predicate);
        if (objs == null || objs.isEmpty()) return new Answer(Kind.ABSENT, null, Set.of());
        Set<String> srcs = new LinkedHashSet<>();
        for (Set<String> s : objs.values()) srcs.addAll(s);
        if (objs.size() > 1) return new Answer(Kind.CONFLICT, null, srcs);
        return new Answer(Kind.VALUE, objs.keySet().iterator().next(), srcs);
    }

    @Override
    public String activeGoal() {
        analyze();
        return goalStack.isEmpty() ? null : goalStack.get(goalStack.size() - 1);
    }

    @Override
    public Set<String> constraints() { analyze(); return constraints; }

    @Override
    public boolean isEstablishedFact(Proposition p) {
        analyze();
        Map<String, LinkedHashSet<String>> objs = table.get(p.key());
        return objs != null && objs.containsKey(p.object());
    }
}
