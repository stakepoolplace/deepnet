package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.*;
import fr.rcrn.cogloop.env.eval.Evaluation;

import java.io.IOException;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Analyses pre-enregistrees : (b) tests contrefactuels apparies de changement de but (meme historique, meme etat, but different : l'action doit
 * changer QUAND le but l'exige), retention de la connaissance valide, hypotheses verifiees, (a) temps CPU compare a la recherche.
 */
public final class CtrlAnalysis {
    private CtrlAnalysis() {}
    static final long LABEL_BUDGET = 20_000;
    static final int STRIDE = 3;

    record TraceStep(int time, boolean newTick, List<Event> events, StateView view, int action) {}

    /** Trajectoire experte (le solveur en ligne agit) enregistree pour le rejeu. */
    static List<TraceStep> expertTrace(Instance in) {
        final List<TraceStep> out = new ArrayList<>();
        Agent a = new Agent() {
            StepBuilder sb; Statement st;
            public String name() { return "EXPERT"; }
            public void begin(Statement s, long seed) { st = s; sb = new StepBuilder(s, true); }
            public Action act(Observation obs) {
                Step step = sb.build(Blind.of(obs));
                Teacher.Label lb = out.size() >= Collector.MAX_STEPS ? null : Teacher.labelOf(st, obs.state(), sb, LABEL_BUDGET);
                int idx = lb == null ? Collector.firstValid(step) : lb.first();
                Action act = sb.decode(idx);
                sb.record(act);
                out.add(new TraceStep(obs.time, obs.newTick, obs.events, obs.state(), idx));
                return act;
            }
        };
        Episode.run(in.scenario, in.id, a, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return out;
    }
    static int firstSupport(double[] t) { for (int j = 0; j < t.length; j++) if (t[j] > 0) return j; return 0; }

    /** Rejoue la trace jusqu'au pas k (actions executees = celles de l'expert), puis decide au pas k avec les evenements `extra` ajoutes. */
    static int decideAt(CtrlNet net, Statement st, List<TraceStep> tr, int k, List<Event> extra) {
        final int[] forced = {0}, result = {0};
        CtrlAgent ag = new CtrlAgent(net, "cf").chooser((s, lg) -> {
            int best = -1;
            for (int j = 0; j < lg.length; j++) if (s.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
            result[0] = Math.max(best, 0);
            return forced[0];
        });
        ag.begin(st, 1);
        java.util.function.Supplier<List<Action>> boom = () -> { throw new IllegalStateException(); };
        for (int j = 0; j <= k; j++) {
            TraceStep t = tr.get(j);
            List<Event> ev = new ArrayList<>(t.events());
            if (j == k) ev.addAll(extra);
            forced[0] = t.action();
            ag.act(new Observation(t.time(), t.newTick(), ev, null, boom, null, 0L));
        }
        return result[0];
    }

    record Pair(Instance in, List<TraceStep> trace, int k, String kind, List<Event> extra, double[] tG, double[] tG2) {}

    static StateView withGoal(StateView v, List<String> g) {
        return new StateView(v.time(), v.deadline(), v.done(), v.voided(), v.running(), v.stock(), v.capacity(), v.usage(), g, v.overcommitted(), v.delays(), v.restoreAt());
    }

    static List<Pair> buildPairs(List<Instance> insts) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<List<Pair>>> fs = new ArrayList<>();
        for (Instance in : insts) fs.add(ex.submit(() -> {
            List<Pair> out = new ArrayList<>();
            Statement st = in.statement();
            List<TraceStep> tr = expertTrace(in);
            StepBuilder enc = new StepBuilder(st, true);
            int n = st.tasks().size();
            boolean[] hasSucc = new boolean[n];
            for (TaskSpec t : st.tasks()) for (String p : t.prerequisites()) hasSucc[st.taskIndex(p)] = true;
            for (int k = 0; k < tr.size(); k += STRIDE) {
                StateView v = tr.get(k).view();
                List<String> g = new ArrayList<>(v.goal());
                Teacher.Label lbg = Teacher.labelOf(st, v, enc, LABEL_BUDGET);
                if (lbg == null) continue;
                double[] tg = lbg.target();
                String drop = null;
                if (g.size() >= 2) for (String x : g) if (!v.isDone(x)) { drop = x; break; }
                if (drop != null) {
                    List<String> g2 = new ArrayList<>(g); g2.remove(drop);
                    Teacher.Label l2 = Teacher.labelOf(st, withGoal(v, g2), enc, LABEL_BUDGET);
                    double[] t2 = l2 == null ? null : l2.target();
                    if (t2 != null) out.add(new Pair(in, tr, k, "DROP", List.of(Event.goalChange(v.time(), List.of(), List.of(drop), -1)), tg, t2));
                }
                String add = null;
                for (int i = 0; i < n && add == null; i++) {
                    String x = st.tasks().get(i).id();
                    if (!hasSucc[i] && !g.contains(x) && !v.isDone(x) && !v.isVoid(x)) add = x;
                }
                if (add != null) {
                    List<String> g2 = new ArrayList<>(g); g2.add(add);
                    Teacher.Label l3 = Teacher.labelOf(st, withGoal(v, g2), enc, LABEL_BUDGET);
                    double[] t2 = l3 == null ? null : l3.target();
                    if (t2 != null) out.add(new Pair(in, tr, k, "ADD", List.of(Event.goalChange(v.time(), List.of(add), List.of(), -1)), tg, t2));
                }
            }
            return out;
        }));
        List<Pair> all = new ArrayList<>();
        for (var f : fs) all.addAll(f.get());
        ex.shutdown();
        return all;
    }

    static boolean disjoint(double[] a, double[] b) { for (int j = 0; j < a.length; j++) if (a[j] > 0 && b[j] > 0) return false; return true; }
    static boolean sameSupport(double[] a, double[] b) { for (int j = 0; j < a.length; j++) if ((a[j] > 0) != (b[j] > 0)) return false; return true; }

    public static void run(List<Arm> arms, int s0, int s1) throws Exception {
        Map<String, List<Instance>> sets = EvalMainSets.base();
        StringBuilder cf = new StringBuilder("jeu;reseau;type;n_exigeants;differe;acc_but;acc_but2;les_deux;n_controle;stable\n");
        StringBuilder ret = new StringBuilder("jeu;agent;episodes_chgt_but;decisions_avant;decisions_apres;dejafait_avant;dejafait_apres;abandons_avant;abandons_apres;faits_perdus;chgts_but_vus;hyp_verifiees;hyp_refutees;gate_moyen;maj_contexte;limite_ressources\n");
        for (String set : List.of("VAL_CAL", "TEST")) {
            List<Instance> insts = sets.get(set);
            long t0 = System.currentTimeMillis();
            List<Pair> pairs = buildPairs(insts);
            int dem = 0, ctl = 0; for (Pair p : pairs) { if (disjoint(p.tG(), p.tG2())) dem++; if (sameSupport(p.tG(), p.tG2())) ctl++; }
            System.out.printf("%s : %d paires contrefactuelles (%d exigeantes, %d de controle) en %d s%n", set, pairs.size(), dem, ctl, (System.currentTimeMillis() - t0) / 1000);
            for (int seed = s0; seed <= s1; seed++) for (Arm arm : arms) {
                CtrlNet net = CtrlMain.loadNet(arm, seed);
                String nm = arm + "_s" + seed;
                for (String kind : List.of("DROP", "ADD", "ALL")) {
                    int nd = 0, diff = 0, accG = 0, accG2 = 0, both = 0, nc = 0, stable = 0;
                    ExecutorService ex = Executors.newFixedThreadPool(3);
                    List<Future<int[]>> fs = new ArrayList<>();
                    for (Pair p : pairs) {
                        if (!kind.equals("ALL") && !p.kind().equals(kind)) continue;
                        boolean d = disjoint(p.tG(), p.tG2()), c = sameSupport(p.tG(), p.tG2());
                        if (!d && !c) continue;
                        fs.add(ex.submit(() -> {
                            int a = decideAt(net, p.in().statement(), p.trace(), p.k(), List.of());
                            int b = decideAt(net, p.in().statement(), p.trace(), p.k(), p.extra());
                            return new int[]{d ? 1 : 0, a != b ? 1 : 0, p.tG()[a] > 0 ? 1 : 0, p.tG2()[b] > 0 ? 1 : 0};
                        }));
                    }
                    for (var f : fs) {
                        int[] r = f.get();
                        if (r[0] == 1) { nd++; diff += r[1]; accG += r[2]; accG2 += r[3]; both += (r[2] == 1 && r[3] == 1) ? 1 : 0; }
                        else { nc++; stable += 1 - r[1]; }
                    }
                    ex.shutdown();
                    cf.append(String.format(Locale.ROOT, "%s;%s;%s;%d;%.4f;%.4f;%.4f;%.4f;%d;%.4f%n", set, nm, kind, nd, rate(diff, nd), rate(accG, nd), rate(accG2, nd), rate(both, nd), nc, rate(stable, nc)));
                }
                System.out.print(cf.substring(cf.lastIndexOf("\n", cf.length() - 2) + 1));
            }
        }
        // retention, hypotheses en execution libre (TEST)
        List<Instance> test = sets.get("TEST");
        List<String> names = new ArrayList<>();
        for (int seed = s0; seed <= s1; seed++) for (Arm arm : arms) names.add(arm + "_s" + seed);
        ret.append(retentionRow("TEST", "GREEDY_LOCAL", test, null, null)).append('\n');
        ret.append(retentionRow("TEST", "SEARCH_B300", test, null, null)).append('\n');
        for (int seed = s0; seed <= s1; seed++) for (Arm arm : arms) ret.append(retentionRow("TEST", arm + "_s" + seed, test, CtrlMain.loadNet(arm, seed), arm + "_s" + seed)).append('\n');
        Files.writeString(CtrlMain.OUT.resolve("ctrl_cf" + CtrlMain.tag + ".csv"), cf.toString());
        Files.writeString(CtrlMain.OUT.resolve("ctrl_retention" + CtrlMain.tag + ".csv"), ret.toString());
        cpuTiming(sets.get("TEST"), s0);
    }
    static double rate(int k, int n) { return n == 0 ? Double.NaN : (double) k / n; }

    static String retentionRow(String set, String name, List<Instance> insts, CtrlNet net, String nm) throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<double[]>> fs = new ArrayList<>();
        for (Instance in : insts) fs.add(ex.submit(() -> {
            Agent a; CtrlAgent ca = null;
            if (net != null) { ca = new CtrlAgent(net, nm); a = Blind.wrap(ca); } else a = name.startsWith("GREEDY") ? new GreedyAgent() : new SearchAgent(300);
            EpisodeResult r = Episode.run(in.scenario, in.id, a, 1, Renderer.Paraphrases.TRAIN, 7001);
            int tc = Integer.MAX_VALUE;
            for (Event e : in.scenario.script) if (e.type == EventType.GOAL_CHANGE) tc = Math.min(tc, e.time);
            double[] o = new double[13];
            if (tc != Integer.MAX_VALUE) {
                o[0] = 1;
                for (EpisodeResult.LogEntry l : r.log()) {
                    boolean post = l.time() >= tc;
                    o[post ? 2 : 1]++;
                    if (!l.accepted() && "ALREADY_DONE".equals(l.reason())) o[post ? 4 : 3]++;
                    if (l.accepted() && l.action().type() == ActionType.ABORT) o[post ? 6 : 5]++;
                }
            }
            if (ca != null) {
                Map<String, Object> d = ca.diagnostics();
                o[7] = (Integer) d.get("factsLost"); o[8] = (Integer) d.get("goalChanges"); o[9] = (Integer) d.get("hypothesesVerified"); o[10] = (Integer) d.get("hypothesesRefuted");
                o[11] = (Integer) d.get("contextUpdates");
            }
            return o;
        }));
        double[] s = new double[13];
        for (var f : fs) { double[] o = f.get(); for (int i = 0; i < 13; i++) s[i] += o[i]; }
        ex.shutdown();
        return String.format(Locale.ROOT, "%s;%s;%.0f;%.0f;%.0f;%.0f;%.0f;%.0f;%.0f;%.0f;%.0f;%.0f;%.0f;%s;%.0f;%.0f", set, name == null ? nm : name, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], "NA", s[11], s[12]);
    }

    /** Temps CPU par episode (un seul fil) : reseau contre recherche ; 40 premieres instances du test. */
    static void cpuTiming(List<Instance> test, int seed) throws IOException {
        List<Instance> l = test.subList(0, 40);
        StringBuilder sb = new StringBuilder("agent;episodes;cpu_ms_par_episode;evals_ou_passes_par_episode;succes\n");
        Map<String, java.util.function.Supplier<Agent>> ag = new LinkedHashMap<>();
        CtrlNet net;
        try { net = CtrlMain.loadNet(Arm.FULL, seed); } catch (IOException e) { net = null; }
        final CtrlNet fnet = net;
        if (fnet != null) ag.put("CTRL_FULL_s" + seed, () -> Blind.wrap(new CtrlAgent(fnet, "ctrl")));
        for (int b : new int[]{100, 300, 1000}) { final int bb = b; ag.put("SEARCH_B" + b, () -> new SearchAgent(bb)); }
        ag.put("GREEDY_LOCAL", GreedyAgent::new);
        for (var e : ag.entrySet()) {
            for (Instance in : l.subList(0, 3)) Episode.run(in.scenario, in.id, e.getValue().get(), 1, Renderer.Paraphrases.TRAIN, 7001);   // echauffement JIT
            double cpu = 0, ev = 0; int ok = 0;
            for (Instance in : l) {
                double c0 = CtrlMain.cpuMs();
                EpisodeResult r = Episode.run(in.scenario, in.id, e.getValue().get(), 1, Renderer.Paraphrases.TRAIN, 7001);
                cpu += CtrlMain.cpuMs() - c0; ev += r.evaluations(); if (r.success()) ok++;
            }
            sb.append(String.format(Locale.ROOT, "%s;%d;%.2f;%.1f;%d%n", e.getKey(), l.size(), cpu / l.size(), ev / l.size(), ok));
        }
        Files.writeString(CtrlMain.OUT.resolve("ctrl_cpu" + CtrlMain.tag + ".csv"), sb.toString());
        System.out.println(sb);
    }
}
