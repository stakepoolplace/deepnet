package fr.rcrn.cogloop.memory;

import fr.rcrn.concept.EpistemicStatus;
import fr.rcrn.context.CognitiveContext;
import fr.rcrn.context.ContextMemory;
import fr.rcrn.neural.ad.Mat;

import java.util.*;

/**
 * CONSERVATION des episodes : capacite bornee, politique d'eviction explicite. Ne fait ni recuperation ni apprentissage
 * (voir AssociativeModel et ReplayConsolidator). Compose ContextMemory (adaptateur de lecture) sans le modifier.
 */
public final class EpisodicMemory {
    /** Entree retenue : l'episode (inchange), la saillance a l'ecriture, l'ordre d'ecriture ; cache de cle/residu du modele (interne). */
    public static final class Entry {
        private final EpisodeRecord record;
        private final double score;
        private final long writeTime;
        private final double[] vector;
        double[] key; double residual; long cacheVersion = -1;
        Entry(EpisodeRecord r, double score, long writeTime) { record = r; this.score = score; this.writeTime = writeTime; vector = r.vector(); }
        public EpisodeRecord record() { return record; }
        public double score() { return score; }
        public long writeTime() { return writeTime; }
        double[] vector() { return vector; }
    }
    public enum Outcome { ADDED, REPLACED, REJECTED }
    public record Offer(Outcome outcome, EpisodeRecord evicted) {}

    private final int capacity;
    private final RetentionPolicy policy;
    private final Random rng;
    private final List<Entry> entries = new ArrayList<>();
    private final Set<String> ids = new HashSet<>();
    private long seen, clock, evictions, rejections;

    public EpisodicMemory(int capacity, RetentionPolicy policy, long seed) {
        if (capacity < 1) throw new IllegalArgumentException("capacite >= 1");
        this.capacity = capacity; this.policy = policy; this.rng = new Random(seed);
    }

    /** Propose un episode avec sa saillance. Les identifiants doivent etre uniques parmi tous les episodes proposes. */
    public Offer offer(EpisodeRecord e, double score) {
        if (Double.isNaN(score)) throw new IllegalArgumentException("saillance NaN");
        seen++;
        if (entries.size() < capacity) { add(e, score); return new Offer(Outcome.ADDED, null); }
        int v = policy.victim(Collections.unmodifiableList(entries), score, seen, rng);
        if (v < 0) { rejections++; return new Offer(Outcome.REJECTED, null); }
        Entry old = entries.get(v);
        ids.remove(old.record.id);
        entries.remove(v);
        evictions++;
        add(e, score);
        return new Offer(Outcome.REPLACED, old.record);
    }

    private void add(EpisodeRecord e, double score) {
        if (!ids.add(e.id)) throw new IllegalStateException("identifiant d'episode deja present : " + e.id);
        entries.add(new Entry(e, score, ++clock));
    }

    public int capacity() { return capacity; }
    public int size() { return entries.size(); }
    public long seen() { return seen; }
    public long evictions() { return evictions; }
    public long rejections() { return rejections; }
    public List<Entry> entries() { return Collections.unmodifiableList(entries); }
    public List<EpisodeRecord> records() { List<EpisodeRecord> l = new ArrayList<>(); for (Entry e : entries) l.add(e.record); return l; }
    public boolean contains(String id) { return ids.contains(id); }

    /** Violations d'integrite (vide si saine) : capacite, unicite, coherence du suivi d'ids, provenance presente. */
    public List<String> checkIntegrity() {
        List<String> v = new ArrayList<>();
        if (entries.size() > capacity) v.add("capacite depassee");
        Set<String> s = new HashSet<>();
        for (Entry e : entries) {
            if (!s.add(e.record.id)) v.add("doublon " + e.record.id);
            if (e.record.provenance == null || e.record.provenance.source() == null) v.add("provenance absente " + e.record.id);
        }
        if (!s.equals(ids)) v.add("index d'ids incoherent");
        return v;
    }

    /** Adaptateur : recopie les cles (projetees par le modele) dans un ContextMemory existant (provenance conservee ; `consolidated` reste faux : rien n'est consolide dans les poids). */
    public ContextMemory toContextMemory(AssociativeModel model) {
        ContextMemory cm = new ContextMemory(Math.max(1, capacity), model.keyDim());
        for (Entry e : entries) {
            Mat emb = Mat.row(model.key(e.vector));
            EpisodeRecord r = e.record;
            cm.add(new CognitiveContext(r.id, emb, List.of(r.provenance.source()), List.of(), r.provenance.source() + ":" + r.provenance.ref() + ":" + r.provenance.step(),
                    EpistemicStatus.FACT, e.score, (int) Math.min(Integer.MAX_VALUE, r.provenance.streamIndex())));
        }
        return cm;
    }
}
