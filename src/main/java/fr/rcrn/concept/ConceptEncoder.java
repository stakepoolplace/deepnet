package fr.rcrn.concept;

import fr.rcrn.neural.Embedding;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Encodeur des concepts ÉLÉMENTAIRES : embedding appris du concept + embedding appris de son type.
 * Les concepts composés (propositions, réifications) ne passent pas par cette table : leurs embeddings sont CALCULÉS
 * par le moteur de composition, sans modifier aucun poids.
 */
public final class ConceptEncoder {
    public static final String EMPTY = "<EMPTY>";
    private final Map<String, Integer> index = new LinkedHashMap<>();
    private final List<VocabEntry> entries = new ArrayList<>();
    private final Embedding concepts, types;
    public final int d;

    public ConceptEncoder(ParamStore ps, int d, List<VocabEntry> vocab, Random rnd) {
        this.d = d;
        add(new VocabEntry(EMPTY, ConceptType.ABSTRACTION));
        for (VocabEntry e : vocab) if (!index.containsKey(e.name())) add(e);
        concepts = new Embedding(ps, "enc.concept", entries.size(), d, rnd);
        types = new Embedding(ps, "enc.type", ConceptType.values().length, d, rnd);
    }

    private void add(VocabEntry e) {
        index.put(e.name(), entries.size());
        entries.add(e);
    }

    public boolean has(String name) { return index.containsKey(name); }

    public int index(String name) {
        Integer i = index.get(name);
        if (i == null) throw new IllegalArgumentException("concept inconnu : " + name);
        return i;
    }

    public int vocabSize() { return entries.size(); }
    public String nameOf(int i) { return entries.get(i).name(); }
    public ConceptType typeOf(String name) { return entries.get(index(name)).type(); }
    public List<String> names() { List<String> n = new ArrayList<>(); for (VocabEntry e : entries) n.add(e.name()); return n; }

    /** Embedding [1 × d] d'un concept élémentaire. */
    public Mat embed(String name) {
        int i = index(name);
        return Ops.add(concepts.lookup(i), types.lookup(entries.get(i).type().ordinal()));
    }

    /** Embeddings [n × d] de plusieurs concepts élémentaires. */
    public Mat embedAll(List<String> names) {
        List<Mat> rows = new ArrayList<>();
        for (String n : names) rows.add(embed(n));
        return Ops.concatRows(rows);
    }
}
