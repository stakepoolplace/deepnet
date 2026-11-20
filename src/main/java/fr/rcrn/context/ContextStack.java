package fr.rcrn.context;

import java.util.*;

/**
 * Pile de CONTRÔLE d'exécution des contextes actifs. Ce n'est pas la structure de la connaissance : le graphe conceptuel reste un
 * graphe (relations multiples). Garde-fous : profondeur maximale, refus des cycles (un contexte déjà dans la pile), détection des
 * transitions répétitives. Les informations à préserver (objectif, résultats, dépendances) vivent dans le graphe et sont
 * seulement référencées ici : dépiler n'efface jamais une pensée.
 */
public final class ContextStack {
    private final Deque<CognitiveContext> stack = new ArrayDeque<>();
    private final List<ContextTransition> transitions = new ArrayList<>();
    private final Map<String, Integer> pairCounts = new HashMap<>();
    private final Map<String, Object> preserved = new LinkedHashMap<>();
    private final int maxDepth, repeatLimit;

    public ContextStack(CognitiveContext root, int maxDepth, int repeatLimit) {
        if (maxDepth < 1) throw new IllegalArgumentException("profondeur maximale >= 1");
        this.maxDepth = maxDepth;
        this.repeatLimit = repeatLimit;
        stack.push(root);
    }

    public CognitiveContext root() { return stack.peekLast(); }
    public CognitiveContext peek() { return stack.peek(); }
    public int depth() { return stack.size(); }
    public boolean contains(String id) { for (CognitiveContext c : stack) if (c.conceptId.equals(id)) return true; return false; }
    public List<ContextTransition> transitions() { return Collections.unmodifiableList(transitions); }

    /** Contextes de la pile, du plus récent au plus ancien. */
    public List<CognitiveContext> active() { return new ArrayList<>(stack); }

    public void push(CognitiveContext c, int step, double gate) {
        if (stack.size() >= maxDepth) throw new IllegalStateException("profondeur maximale de la pile dépassée (" + maxDepth + ")");
        if (contains(c.conceptId)) throw new IllegalStateException("cycle de contextes refusé : " + c.conceptId);
        String from = stack.peek().conceptId;
        stack.push(c);
        record(new ContextTransition(ContextTransition.Type.PUSH, from, c.conceptId, step, gate));
    }

    public CognitiveContext pop(int step) {
        if (stack.size() <= 1) throw new IllegalStateException("le contexte racine ne se dépile pas");
        CognitiveContext c = stack.pop();
        record(new ContextTransition(ContextTransition.Type.POP, c.conceptId, stack.peek().conceptId, step, 0));
        return c;
    }

    public void keep(int step) { record(new ContextTransition(ContextTransition.Type.KEEP, stack.peek().conceptId, stack.peek().conceptId, step, 1)); }

    private void record(ContextTransition t) {
        transitions.add(t);
        pairCounts.merge(t.type() + "|" + t.from() + "|" + t.to(), 1, Integer::sum);
    }

    /** vrai si une même transition se répète plus que la limite (boucle de contextes). */
    public boolean repetitive() {
        for (int n : pairCounts.values()) if (n > repeatLimit) return true;
        return false;
    }

    /** Informations conservées à travers les changements de contexte (objectif initial, résultats intermédiaires...). */
    public void preserve(String key, Object value) { preserved.put(key, value); }
    public Object preserved(String key) { return preserved.get(key); }
    public Map<String, Object> preservedAll() { return Collections.unmodifiableMap(preserved); }
}
