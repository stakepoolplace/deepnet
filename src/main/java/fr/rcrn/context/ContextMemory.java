package fr.rcrn.context;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Mémoire de contextes (dans le graphe de travail). Politique de consolidation EXPLICITE : un contexte est d'abord provisoire ;
 * `consolidate` le marque durable (utile) ; en cas de dépassement de capacité, on évince d'abord les contextes provisoires les
 * moins récemment utilisés. Écrire ou lire cette mémoire ne modifie AUCUN poids du réseau.
 */
public final class ContextMemory {
    private final LinkedHashMap<String, CognitiveContext> items = new LinkedHashMap<>();
    private final int capacity, d;
    private long clock = 0;

    public ContextMemory(int capacity, int d) {
        if (capacity < 1) throw new IllegalArgumentException("capacité >= 1");
        this.capacity = capacity;
        this.d = d;
    }

    /** Refuse les embeddings invalides (forme incorrecte, NaN, Inf). */
    public void add(CognitiveContext c) {
        if (!ContextEmbedding.isValid(c.embedding, d)) throw new IllegalArgumentException("embedding de contexte invalide : " + c.conceptId);
        c.lastUsed = ++clock;
        items.put(c.conceptId, c);
        while (items.size() > capacity) evict();
    }

    private void evict() {
        CognitiveContext victim = null;
        for (CognitiveContext c : items.values())
            if (!c.consolidated && (victim == null || c.lastUsed < victim.lastUsed)) victim = c;
        if (victim == null) for (CognitiveContext c : items.values()) if (victim == null || c.lastUsed < victim.lastUsed) victim = c;
        items.remove(victim.conceptId);
    }

    public boolean isEmpty() { return items.isEmpty(); }
    public int size() { return items.size(); }
    public boolean contains(String id) { return items.containsKey(id); }
    public CognitiveContext get(String id) { return items.get(id); }
    public List<CognitiveContext> contexts() { return new ArrayList<>(items.values()); }

    public void consolidate(Collection<String> ids) { for (String id : ids) if (items.containsKey(id)) items.get(id).consolidated = true; }

    public void touch(String id) {
        CognitiveContext c = items.get(id);
        if (c != null) { c.uses++; c.lastUsed = ++clock; }
    }

    /** Embeddings stockés [n × d] (les nœuds peuvent appartenir au ruban courant : le gradient traverse la mémoire pendant l'entraînement). */
    public Mat embeddings() {
        List<Mat> rows = new ArrayList<>();
        for (CognitiveContext c : items.values()) rows.add(c.embedding);
        return Ops.concatRows(rows);
    }

    public void clear() { items.clear(); }
}
