package fr.rcrn.arc;

import java.util.*;

/** v12 (docs/ARC3_V12_PREREGISTRATION_2026-12-02.md): construction of abstract, reusable concepts from click interactions.
 * Episodic memory: the event log (what was clicked, with which colour-free-by-default attributes, whether it responded, and which objects had
 * responded earlier in the same life). Semantic memory: schemas = conditioning relations "an object of role B responds only after an object
 * of role A has responded", where a role is a pattern over generic perceptual attributes (colour, shape, size, containment) whose values
 * differing between merged instances become variables (anti-unification, "*"). Schemas are hypotheses scored on the log (prediction
 * accuracy, counter-examples) with a description-length cost (non-variable attributes); nothing about what A or B should look like is coded. */
public final class ConceptMemory {
    static final String[] ATTR = {"col", "shape", "w", "h", "in"}; static final String ANY = "*";
    public boolean anti = true, mdl = true; // ablations: no variables / no consistency check on merges
    /** A conditioning schema: role patterns for the enabler (a) and the enabled object (b); prior counts come from a loaded store. */
    public static final class Schema { final String[] a, b; int ok0, fail0, ok, fail, founders;
        Schema(String[] a, String[] b) { this.a = a; this.b = b; }
        int specificity() { int s = 0; for (String x : a) if (!x.equals(ANY)) s++; for (String x : b) if (!x.equals(ANY)) s++; return s; }
        int n() { return ok + fail + ok0 + fail0; } double acc() { return (ok + ok0 + 1.0) / (n() + 2.0); }
        boolean reliable() { return ok + ok0 >= 2 && acc() >= 0.75 && fail + fail0 <= 0.25 * n(); }
        String key() { return String.join(",", a) + ">" + String.join(",", b); }
        @Override public String toString() { return pat(a) + " enables " + pat(b) + String.format(Locale.ROOT, " [ok %d fail %d spec %d]", ok + ok0, fail + fail0, specificity()); } }
    static String pat(String[] p) { StringBuilder s = new StringBuilder("("); for (int i = 0; i < p.length; i++) { if (i > 0) s.append(' '); s.append(ATTR[i]).append('=').append(p[i]); } return s.append(')').toString(); }
    static boolean match(String[] pat, String[] x) { for (int i = 0; i < pat.length; i++) if (!pat[i].equals(ANY) && !pat[i].equals(x[i])) return false; return true; }

    /** Episodic event: first-activation click on an object (it had not yet responded in this life). */
    record Event(String[] target, List<String[]> enablers, boolean responded) {}
    final List<Event> log = new ArrayList<>(); public static final int MAX_LOG = 600;
    public final List<Schema> schemas = new ArrayList<>();
    // state of the current life
    final Map<String,String[]> inert = new HashMap<>(); final Map<String,Integer> inertAt = new HashMap<>(); final Map<String,String[]> responded = new LinkedHashMap<>(); final Map<String,Integer> respondedAt = new HashMap<>(); int tick = 0;
    public int predictions = 0, predictionsOk = 0, founded = 0;

    public void resetLife() { inert.clear(); inertAt.clear(); responded.clear(); respondedAt.clear(); tick = 0; }
    /** Forget the schemas and log (condition B: no semantic memory across levels). */
    public void forget() { schemas.clear(); log.clear(); }

    static String[] attrs(ObjectModel.Scene S, int i) {
        CognitiveMap.Seg s = S.seg(i); int bw = s.maxX() - s.minX() + 1, bh = s.maxY() - s.minY() + 1; long h = 1469598103934665603L; int[] rel = new int[s.cells().length];
        for (int k = 0; k < rel.length; k++) { int c = s.cells()[k]; rel[k] = (c / S.w - s.minY()) * 128 + (c % S.w - s.minX()); } Arrays.sort(rel); for (int r : rel) { h ^= r; h *= 1099511628211L; }
        boolean in = false; for (int j : S.objs) { if (j == i) continue; CognitiveMap.Seg t = S.seg(j); if (t.minX() <= s.minX() && t.maxX() >= s.maxX() && t.minY() <= s.minY() && t.maxY() >= s.maxY() && t.area() > s.area()) { in = true; break; } }
        return new String[]{String.valueOf(s.colour()), Long.toHexString(h), String.valueOf(bw), String.valueOf(bh), in ? "1" : "0"};
    }
    static String loc(ObjectModel.Scene S, int i) { CognitiveMap.Seg s = S.seg(i); return s.minX() + "," + s.minY() + "," + s.maxX() + "," + s.maxY(); }

    /** Would an object with these attributes respond now? true / false / null (no reliable schema covers it). */
    public Boolean predict(String[] target) {
        Schema best = null; for (Schema s : schemas) if (s.reliable() && match(s.b, target) && (best == null || s.acc() > best.acc() || (s.acc() == best.acc() && s.specificity() > best.specificity()))) best = s;
        if (best == null) return null;
        for (String[] e : responded.values()) if (match(best.a, e)) return true; return false;
    }
    public Boolean predictAt(ObjectModel.Scene S, int x, int y) {
        if (x < 0 || y < 0 || x >= S.w || y >= S.h) return null; int i = S.segOf[y * S.w + x]; if (!S.isObj(i) || responded.containsKey(loc(S, i))) return null; return predict(attrs(S, i)); }
    /** Epistemic value of clicking object i (v12-d): high for an object that matches the enabling role of a reliable schema when objects of
     * the enabled role are inert now; low for an object predicted inert; null if the memory has no opinion. */
    public Double epistemicValue(ObjectModel.Scene S, int i) {
        if (!S.isObj(i) || responded.containsKey(loc(S, i))) return null; String[] t = attrs(S, i);
        Boolean p = predict(t); if (p != null && !p) { for (Schema s : schemas) if (s.reliable() && match(s.b, t)) { for (String[] e : responded.values()) if (match(s.a, e)) return null; } return 0.0; }
        for (Schema s : schemas) if (s.reliable() && match(s.a, t)) for (String[] b : inert.values()) if (match(s.b, b)) return 1.0;
        return null; }

    /** Observes a click on the object at (x, y) of scene S (before the transition) and whether the frame responded. */
    public void observeClick(ObjectModel.Scene S, int x, int y, boolean resp) {
        tick++; if (x < 0 || y < 0 || x >= S.w || y >= S.h) return; int i = S.segOf[y * S.w + x]; if (!S.isObj(i)) return; String k = loc(S, i); String[] t = attrs(S, i);
        if (responded.containsKey(k)) return; // only first activations carry the conditioning information
        List<String[]> en = new ArrayList<>(responded.values());
        Boolean p = predict(t); if (p != null) { predictions++; if (p == resp) predictionsOk++; }
        if (log.size() >= MAX_LOG) log.remove(0); log.add(new Event(t, en, resp));
        if (resp) {
            boolean wasInert = inert.containsKey(k); responded.put(k, t); respondedAt.put(k, tick);
            if (wasInert) { int since = inertAt.get(k); for (var e : responded.entrySet()) { if (e.getKey().equals(k) || respondedAt.get(e.getKey()) < since) continue; propose(e.getValue(), t); } }
            inert.remove(k); inertAt.remove(k);
        } else { inert.put(k, t); inertAt.put(k, tick); }
        rescore();
    }
    /** Candidate schema from an observed enabling sequence: the exact instance, and its anti-unification with every known schema. */
    void propose(String[] a, String[] b) {
        Schema inst = new Schema(a.clone(), b.clone()); founded++; add(inst);
        if (!anti) return;
        for (Schema s : new ArrayList<>(schemas)) { if (s == inst) continue;
            List<int[]> diff = new ArrayList<>(); // differing attributes: {role (0 = enabler, 1 = enabled), index}
            for (int i = 0; i < a.length; i++) { if (!s.a[i].equals(a[i])) diff.add(new int[]{0, i}); if (!s.b[i].equals(b[i])) diff.add(new int[]{1, i}); }
            if (diff.isEmpty() || diff.size() > 8) continue;
            // least general generalisations: every subset of the differing attributes becomes variable; the consistent ones are kept (most general first)
            List<Schema> ok = new ArrayList<>();
            for (int mask = (1 << diff.size()) - 1; mask >= 1; mask--) { String[] ga = s.a.clone(), gb = s.b.clone();
                for (int d = 0; d < diff.size(); d++) if ((mask >> d & 1) != 0) { int[] q = diff.get(d); if (q[0] == 0) ga[q[1]] = ANY; else gb[q[1]] = ANY; }
                Schema g = new Schema(ga, gb); if (g.key().equals(s.key())) continue; boolean covered = false; for (Schema o : ok) if (moreGeneral(o, g)) { covered = true; break; } if (covered) continue;
                if (!mdl || consistent(g)) ok.add(g); }
            for (Schema g : ok) add(g); }
        prune();
    }
    static boolean moreGeneral(Schema g1, Schema g2) { boolean strict = false; for (int i = 0; i < g1.a.length; i++) { if (!g1.a[i].equals(ANY) && !g1.a[i].equals(g2.a[i])) return false; if (!g1.b[i].equals(ANY) && !g1.b[i].equals(g2.b[i])) return false; if (g1.a[i].equals(ANY) && !g2.a[i].equals(ANY)) strict = true; if (g1.b[i].equals(ANY) && !g2.b[i].equals(ANY)) strict = true; } return strict; }
    /** MDL pruning: a schema is dropped when a more general one explains at least as many events without more counter-examples. */
    void prune() { rescore(); List<Schema> drop = new ArrayList<>(); for (Schema g2 : schemas) for (Schema g1 : schemas) if (g1 != g2 && moreGeneral(g1, g2) && g1.ok + g1.ok0 >= g2.ok + g2.ok0 && g1.fail + g1.fail0 <= g2.fail + g2.fail0) { drop.add(g2); break; } schemas.removeAll(drop); }
    static String[] unify(String[] p, String[] x) { String[] r = new String[p.length]; for (int i = 0; i < p.length; i++) r[i] = p[i].equals(x[i]) ? p[i] : ANY; return r; }
    void add(Schema s) { for (Schema o : schemas) if (o.key().equals(s.key())) { o.founders++; return; } s.founders = 1; schemas.add(s); }
    /** A generalisation is accepted only if it makes no wrong prediction on the episodic log and covers at least one event. */
    boolean consistent(Schema g) { int ok = 0; for (Event e : log) { if (!match(g.b, e.target)) continue; boolean pred = false; for (String[] x : e.enablers) if (match(g.a, x)) { pred = true; break; } if (pred != e.responded) return false; ok++; } return ok >= 1; }
    /** Recomputes ok / fail of every schema on the log; drops schemas with more counter-examples than support (revision). */
    void rescore() {
        for (Schema s : schemas) { s.ok = 0; s.fail = 0; for (Event e : log) { if (!match(s.b, e.target)) continue; boolean pred = false; for (String[] x : e.enablers) if (match(s.a, x)) { pred = true; break; } if (pred == e.responded) s.ok++; else s.fail++; } }
        schemas.removeIf(s -> s.fail + s.fail0 > s.ok + s.ok0 + 1);
        if (schemas.size() > 40) { schemas.sort(Comparator.comparingDouble((Schema s) -> -(s.ok + s.ok0 - 2.0 * (s.fail + s.fail0) - 0.3 * s.specificity()))); while (schemas.size() > 40) schemas.remove(schemas.size() - 1); } // MDL-style bound
    }
    /** Store (semantic memory only: abstract schemas with counts, no frames, no trajectories). */
    public List<String> export() { List<String> out = new ArrayList<>(); for (Schema s : schemas) if (s.reliable()) out.add(String.join("|", s.a) + ">" + String.join("|", s.b) + ">" + (s.ok + s.ok0) + ">" + (s.fail + s.fail0)); return out; }
    public void load(List<String> lines) { for (String l : lines) { String[] p = l.split(">"); if (p.length < 4) continue; Schema s = new Schema(p[0].split("\\|", -1), p[1].split("\\|", -1)); if (s.a.length != ATTR.length || s.b.length != ATTR.length) continue; s.ok0 = Integer.parseInt(p[2]); s.fail0 = Integer.parseInt(p[3]); s.founders = 1; add(s); } }
    public List<String> describe() { List<String> o = new ArrayList<>(); for (Schema s : schemas) if (s.reliable()) o.add(s.toString()); return o; }
}
