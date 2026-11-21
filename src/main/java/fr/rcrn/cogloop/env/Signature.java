package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Signature structurelle invariante aux renommages : raffinement de Weisfeiler-Lehman (3 tours) sur le graphe de taches attribue
 * (durees, modes, demandes, stocks, objectif), multiset des couleurs, multi-ensemble de ressources/stocks, evenements (type, temps, amplitude,
 * couleur de la cible) ; les echeances sont EXCLUES (derivees de la marge, pas de la structure). Deux instances isomorphes (a renommage ppres) ont la meme signature.
 */
public final class Signature {
    private Signature() {}
    private static long mix(long h, long v) { h ^= v + 0x9E3779B97F4A7C15L + (h << 6) + (h >>> 2); h *= 0xBF58476D1CE4E5B9L; h ^= h >>> 31; return h; }

    public static long of(Scenario sc) {
        Statement st = sc.statement; int n = st.tasks().size();
        Set<String> goal0 = new HashSet<>(st.goal()), goalF = sc.finalGoal();
        long[] col = new long[n];
        for (int i = 0; i < n; i++) {
            TaskSpec t = st.tasks().get(i);
            long h = 17;
            List<Long> modes = new ArrayList<>();
            for (Mode m : t.modes()) {
                long mh = m.duration();
                int[] d = m.demand();
                List<Long> dl = new ArrayList<>();
                for (int r = 0; r < d.length; r++) if (d[r] > 0) dl.add((long) st.resources().get(r).capacity() * 100 + d[r]);
                Collections.sort(dl); for (long v : dl) mh = mix(mh, v);
                modes.add(mh);
            }
            Collections.sort(modes); for (long v : modes) h = mix(h, v);
            h = mix(h, Arrays.hashCode(sortedNonZero(t.consumes())));
            h = mix(h, Arrays.hashCode(sortedNonZero(t.produces())));
            h = mix(h, (goal0.contains(t.id()) ? 1 : 0) + (goalF.contains(t.id()) ? 2 : 0));
            col[i] = h;
        }
        List<List<Integer>> succ = new ArrayList<>(); for (int i = 0; i < n; i++) succ.add(new ArrayList<>());
        for (int i = 0; i < n; i++) for (String p : st.tasks().get(i).prerequisites()) succ.get(st.taskIndex(p)).add(i);
        for (int round = 0; round < 3; round++) {
            long[] nc = new long[n];
            for (int i = 0; i < n; i++) {
                List<Long> pl = new ArrayList<>(), sl = new ArrayList<>();
                for (String p : st.tasks().get(i).prerequisites()) pl.add(col[st.taskIndex(p)]);
                for (int s : succ.get(i)) sl.add(col[s]);
                Collections.sort(pl); Collections.sort(sl);
                long h = mix(col[i], 1);
                for (long v : pl) h = mix(h, v);
                h = mix(h, 2);
                for (long v : sl) h = mix(h, v);
                nc[i] = h;
            }
            col = nc;
        }
        long h = 99;
        long[] sorted = col.clone(); Arrays.sort(sorted);
        for (long v : sorted) h = mix(h, v);
        List<Long> rs = new ArrayList<>(); for (ResourceSpec r : st.resources()) rs.add((long) r.capacity()); Collections.sort(rs);
        for (long v : rs) h = mix(h, v + 1000);
        List<Long> ss = new ArrayList<>(); for (StockSpec s : st.stocks()) ss.add((long) s.initial()); Collections.sort(ss);
        for (long v : ss) h = mix(h, v + 2000);
        List<Long> ev = new ArrayList<>();
        for (Event e : sc.script) {
            long eh = mix(e.type.ordinal(), e.time);
            eh = mix(eh, e.amount * 7L + e.duration * 13L);
            if (e.task != null) eh = mix(eh, col[st.taskIndex(e.task)]);
            if (e.resource != null) eh = mix(eh, st.resources().get(st.resourceIndex(e.resource)).capacity());
            for (String a : e.add) eh = mix(eh, col[st.taskIndex(a)]);
            eh = mix(eh, 5);
            for (String a : e.drop) eh = mix(eh, col[st.taskIndex(a)]);
            ev.add(eh);
        }
        Collections.sort(ev); for (long v : ev) h = mix(h, v);
        return h;
    }
    private static int[] sortedNonZero(int[] a) { return Arrays.stream(a).filter(v -> v > 0).sorted().toArray(); }
}
