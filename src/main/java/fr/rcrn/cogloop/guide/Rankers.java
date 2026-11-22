package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.neural.ad.Tape;

import java.lang.management.ManagementFactory;
import java.util.*;

/** Les rankers : DEFAULT (ordre d'origine), GREEDY_PRIORITY, RANDOM (sans reseau) et NET (reseau appris). */
public final class Rankers {
    private Rankers() {}

    /** Controle 1 : ordre par defaut du solveur (aucun reseau). */
    public static Ranker defaultOrder() {
        return new Ranker() {
            @Override public String name() { return "DEFAULT"; }
            @Override public void begin(Statement st, long seed) {}
            @Override public GuidedSolver.Ranking rank() { return null; }
        };
    }

    /** Controle 2 : heuristique du glouton codee a la main (duree minimale la plus longue d'abord ; modes du plus court). Aucun reseau. */
    public static Ranker greedyPriority() {
        return new Ranker() {
            private int[] order;
            @Override public String name() { return "GREEDY_PRIORITY"; }
            @Override public void begin(Statement st, long seed) {
                int n = st.tasks().size();
                Integer[] o = new Integer[n]; for (int i = 0; i < n; i++) o[i] = i;
                int[] md = new int[n];
                for (int i = 0; i < n; i++) md[i] = st.tasks().get(i).modes().stream().mapToInt(Mode::duration).min().getAsInt();
                Arrays.sort(o, (a, b) -> md[a] != md[b] ? Integer.compare(md[b], md[a]) : st.tasks().get(a).id().compareTo(st.tasks().get(b).id()));
                order = new int[n]; for (int i = 0; i < n; i++) order[i] = o[i];
            }
            @Override public GuidedSolver.Ranking rank() { return new GuidedSolver.Ranking(order, null, null); }
        };
    }

    /** Controle de separation : ordre ALEATOIRE (taches et modes), deterministe selon (graine, numero de replanification). */
    public static Ranker random() {
        return new Ranker() {
            private int n; private int[] nm; private Random r; private long seed;
            @Override public String name() { return "RANDOM"; }
            @Override public void begin(Statement st, long sd) {
                n = st.tasks().size(); nm = new int[n]; for (int i = 0; i < n; i++) nm[i] = st.tasks().get(i).modes().size();
                seed = sd; r = new Random(sd * 1_000_003L + 17);
            }
            @Override public GuidedSolver.Ranking rank() {
                List<Integer> l = new ArrayList<>(); for (int i = 0; i < n; i++) l.add(i);
                Collections.shuffle(l, r);
                int[] o = new int[n]; for (int i = 0; i < n; i++) o[i] = l.get(i);
                int[][] mo = new int[n][];
                for (int i = 0; i < n; i++) { List<Integer> m = new ArrayList<>(); for (int j = 0; j < nm[i]; j++) m.add(j); Collections.shuffle(m, r); mo[i] = m.stream().mapToInt(Integer::intValue).toArray(); }
                return new GuidedSolver.Ranking(o, mo, null);
            }
        };
    }

    /**
     * Reseau appris : une passe avant par decision (comme CtrlAgent : etat recurrent alimente par l'action effectivement executee), observation
     * AVEUGLE seulement. Le classement = logits START(i,m) du reseau (priorite de tache = max sur les modes ; ordre des modes = logits decroissants).
     * {@code pruneK > 0} : le premier tick du plan ne peut demarrer que les pruneK taches les mieux classees.
     */
    public static final class NetRanker implements Ranker {
        private final CtrlNet net; private final String name; private final int pruneK;
        private StepBuilder sb; private CtrlNet.Rec rec; private boolean exhausted; private int n; private int[] nm;
        private double[] logits; private long passes, cpu;
        private static final java.lang.management.ThreadMXBean TM = ManagementFactory.getThreadMXBean();

        public NetRanker(CtrlNet net, String name, int pruneK) { this.net = net; this.name = name; this.pruneK = pruneK; }
        @Override public String name() { return name; }
        @Override public boolean isNet() { return true; }
        @Override public long passes() { return passes; }
        @Override public long cpuNanos() { return cpu; }
        @Override public void begin(Statement st, long seed) {
            sb = new StepBuilder(st, net.arm.useGoal); rec = null; exhausted = false; logits = null; passes = 0; cpu = 0;
            n = st.tasks().size(); nm = new int[n]; for (int i = 0; i < n; i++) nm[i] = st.tasks().get(i).modes().size();
        }
        @Override public void observe(Observation blind) {
            if (exhausted) { logits = null; return; }
            long t0 = TM.getCurrentThreadCpuTime();
            Step st;
            try { st = sb.build(blind); }
            catch (IllegalStateException ex) { exhausted = true; logits = null; return; }
            Tape.reset();
            CtrlNet.Out o = net.forward(st, rec);
            passes++;
            logits = o.logits.v.clone();
            rec = new CtrlNet.Rec(); rec.s = o.next.s.detach(); rec.mem = o.next.mem.detach();
            cpu += TM.getCurrentThreadCpuTime() - t0;
        }
        @Override public void executed(Action a) { if (sb != null && !exhausted) sb.record(a); }
        @Override public double logit(Action a) { return logits == null ? Double.NaN : logits[sb.encode(a)]; }
        @Override public GuidedSolver.Ranking rank() {
            if (logits == null) return null;
            final double[] lg = logits;
            double[] score = new double[n];
            int[][] mo = new int[n][];
            for (int i = 0; i < n; i++) {
                Integer[] ms = new Integer[nm[i]]; for (int m = 0; m < nm[i]; m++) ms[m] = m;
                final int fi = i;
                Arrays.sort(ms, (a, b) -> { int c = Double.compare(lg[Step.startIndex(fi, b)], lg[Step.startIndex(fi, a)]); return c != 0 ? c : Integer.compare(a, b); });
                mo[i] = new int[nm[i]]; for (int m = 0; m < nm[i]; m++) mo[i][m] = ms[m];
                score[i] = lg[Step.startIndex(i, mo[i][0])];
            }
            Integer[] o = new Integer[n]; for (int i = 0; i < n; i++) o[i] = i;
            Arrays.sort(o, (a, b) -> { int c = Double.compare(score[b], score[a]); return c != 0 ? c : Integer.compare(a, b); });
            int[] order = new int[n]; for (int i = 0; i < n; i++) order[i] = o[i];
            boolean[] allowed = null;
            if (pruneK > 0) { allowed = new boolean[n]; for (int i = 0; i < Math.min(pruneK, n); i++) allowed[order[i]] = true; }
            return new GuidedSolver.Ranking(order, mo, allowed);
        }
    }
}
