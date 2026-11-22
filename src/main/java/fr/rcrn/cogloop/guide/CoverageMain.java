package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.diag.ActionAudit;
import fr.rcrn.cogloop.diag.DiagIO;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.GreedyAgent;
import fr.rcrn.neural.ad.Tape;

import java.io.PrintWriter;
import java.util.*;
import java.util.concurrent.*;

/**
 * Etape 0 : couverture top-K du reseau (classement des actions LEGALES par logit) sur les grands etats de VAL_CAL, contre les valeurs exactes de
 * l'executeur (ActionAudit.value, ExactSolverFix). Usage : CoverageMain seedFrom seedTo proofBudget [stride=1] [maxInstances=all].
 * Sortie : results/step0_states.csv (une ligne par etat) ; agregats par analyse Python (tools/analyze_step0.py).
 */
public final class CoverageMain {
    static final int CAP_STEPS = 150;

    public static void main(String[] a) throws Exception {
        int s0 = Integer.parseInt(a[0]), s1 = Integer.parseInt(a[1]); long proof = Long.parseLong(a[2]);
        int stride = a.length > 3 ? Integer.parseInt(a[3]) : 1; int maxInst = a.length > 4 ? Integer.parseInt(a[4]) : Integer.MAX_VALUE;
        List<Instance> inst = DiagIO.sets().get("VAL_CAL"); if (inst.size() > maxInst) inst = inst.subList(0, maxInst);
        String out = System.getProperty("guide.out", "step0_states.csv");
        try (PrintWriter w = DiagIO.txt(GuideIO.OUT.resolve(out))) {
            w.println("seed;instance;nNeeded;t;nLegal;nEQ;feasible;proven;minValue;rank_net;rank_default;rank_greedy;best_eq_is_wait;net_argmax_is_eq;hasNeededStart");
            for (int s = s0; s <= s1; s++) {
                CtrlNet net = GuideIO.model(s);
                long t0 = System.currentTimeMillis();
                ExecutorService ex = Executors.newFixedThreadPool(3);
                List<Future<List<String>>> fs = new ArrayList<>();
                final int seed = s; final int fstride = stride; final long fproof = proof;
                for (Instance in : inst) fs.add(ex.submit(() -> episode(seed, net, in, fproof, fstride)));
                int rows = 0;
                for (var f : fs) for (String l : f.get()) { w.println(l); rows++; }
                w.flush(); ex.shutdown();
                System.out.printf("step0 s%d : %d etats (%d s)%n", s, rows, (System.currentTimeMillis() - t0) / 1000);
            }
        }
    }

    static List<String> episode(int seed, CtrlNet net, Instance in, long proof, int stride) {
        final List<String> rows = new ArrayList<>(); final Set<String> seen = new HashSet<>(); final Statement st = in.statement(); final int n = st.tasks().size();
        final int[] cnt = {0}, ord = {0};
        Agent ag = new Agent() {
            StepBuilder sb; CtrlNet.Rec rec; boolean ex;
            @Override public String name() { return "POL"; }
            @Override public void begin(Statement s, long sd) { sb = new StepBuilder(s, net.arm.useGoal); rec = null; ex = false; }
            @Override public Action act(Observation full) {
                if (ex) return Action.WAIT;
                Step step;
                try { step = sb.build(Blind.of(full)); } catch (IllegalStateException e) { ex = true; return Action.WAIT; }
                Tape.reset();
                CtrlNet.Out o = net.forward(step, rec);
                double[] lg = o.logits.v;
                int best = -1;
                for (int j = 0; j < lg.length; j++) if (step.valid[j] && (best < 0 || lg[j] > lg[best])) best = j;
                if (best < 0) best = 0;
                if (cnt[0]++ < CAP_STEPS) {
                    String key = ExecState.fromView(st, full.state()).key();
                    if (seen.add(key) && (ord[0]++ % stride == 0)) audit(rows, seed, in, full, sb, lg, proof);
                }
                rec = new CtrlNet.Rec(); rec.s = o.next.s.detach(); rec.mem = o.next.mem.detach();
                Action act = sb.decode(best); sb.record(act); return act;
            }
        };
        Episode.run(in.scenario, in.id, ag, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return rows;
    }

    static void audit(List<String> rows, int seed, Instance in, Observation full, StepBuilder sb, double[] lg, long proof) {
        Statement st = in.statement();
        ExecState cur = ExecState.fromView(st, full.state());
        List<Action> legal = cur.legalActions();
        int N = legal.size(); int[] val = new int[N]; boolean allProven = true; int min = ActionAudit.INF;
        for (int i = 0; i < N; i++) {
            int[] v = ActionAudit.value(cur, legal.get(i), proof);
            if (v == null) { val[i] = ActionAudit.INF; continue; }
            val[i] = v[0]; if (v[1] == 0) allProven = false; min = Math.min(min, v[0]);
        }
        boolean feasible = min != ActionAudit.INF;
        boolean[] eq = new boolean[N]; int nEq = 0;
        for (int i = 0; i < N; i++) if (feasible && val[i] == min) { eq[i] = true; nEq++; }
        int rNet = rank(legal, eq, (x, y) -> Double.compare(lg[sb.encode(y)], lg[sb.encode(x)]));
        double[] tail = tails(st);
        Comparator<Action> def = defaultOrder(st, tail);
        int rDef = rank(legal, eq, def);
        Action g = GreedyAgent.decide(st, full.state());
        int rGreedy = rank(legal, eq, (x, y) -> x.equals(g) ? (y.equals(g) ? 0 : -1) : y.equals(g) ? 1 : def.compare(x, y));
        Action netTop = null; for (Action l : legal) if (netTop == null || lg[sb.encode(l)] > lg[sb.encode(netTop)]) netTop = l;
        boolean netTopEq = false; for (int i = 0; i < N; i++) if (legal.get(i).equals(netTop) && eq[i]) netTopEq = true;
        boolean bestEqWait = false; for (int i = 0; i < N; i++) if (eq[i] && legal.get(i).type() == ActionType.WAIT) bestEqWait = true;
        Set<String> need = fr.rcrn.cogloop.env.agent.Needs.needed(st, full.state());
        boolean neededStart = false; for (Action l : legal) if (l.type() == ActionType.START && need.contains(l.task())) neededStart = true;
        rows.add(String.format(Locale.ROOT, "%d;%s;%d;%d;%d;%d;%d;%d;%d;%d;%d;%d;%d;%d;%d", seed, in.id, in.nNeeded, full.time, N, nEq, feasible ? 1 : 0, allProven ? 1 : 0, feasible ? min : -1,
                feasible ? rNet : -1, feasible ? rDef : -1, feasible ? rGreedy : -1, bestEqWait ? 1 : 0, netTopEq ? 1 : 0, neededStart ? 1 : 0));
    }

    /** Rang (1-based) de la premiere action EQ dans l'ordre du comparateur. */
    static int rank(List<Action> legal, boolean[] eq, Comparator<Action> cmp) {
        Integer[] idx = new Integer[legal.size()]; for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> { int c = cmp.compare(legal.get(a), legal.get(b)); return c != 0 ? c : Integer.compare(a, b); });
        for (int r = 0; r < idx.length; r++) if (eq[idx[r]]) return r + 1;
        return -1;
    }

    static double[] tails(Statement st) {
        int n = st.tasks().size(); double[] tail = new double[n]; boolean ch = true;
        int[] md = new int[n]; for (int i = 0; i < n; i++) md[i] = st.tasks().get(i).modes().stream().mapToInt(Mode::duration).min().getAsInt();
        for (int i = 0; i < n; i++) tail[i] = md[i];
        for (int it = 0; it < n + 1 && ch; it++) {
            ch = false;
            for (int x = 0; x < n; x++) for (String p : st.tasks().get(x).prerequisites()) { int pi = st.taskIndex(p); double v = md[pi] + tail[x]; if (v > tail[pi]) { tail[pi] = v; ch = true; } }
        }
        return tail;
    }

    /** Ordre par defaut du solveur sur les actions : START par queue decroissante (modes du plus court), puis WAIT, puis ABORT. */
    static Comparator<Action> defaultOrder(Statement st, double[] tail) {
        return (x, y) -> {
            int kx = key(x), ky = key(y);
            if (kx != ky) return Integer.compare(kx, ky);
            if (x.type() == ActionType.START) {
                int ix = st.taskIndex(x.task()), iy = st.taskIndex(y.task());
                if (ix != iy) { int c = Double.compare(tail[iy], tail[ix]); return c != 0 ? c : Integer.compare(ix, iy); }
                int dx = st.tasks().get(ix).modes().get(x.mode()).duration(), dy = st.tasks().get(iy).modes().get(y.mode()).duration();
                return dx != dy ? Integer.compare(dx, dy) : Integer.compare(x.mode(), y.mode());
            }
            return x.task() == null || y.task() == null ? 0 : x.task().compareTo(y.task());
        };
    }
    static int key(Action a) { return a.type() == ActionType.START ? 0 : a.type() == ActionType.WAIT ? 1 : 2; }
}
