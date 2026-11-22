package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.ctrl.Blind;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.ctrl.StepBuilder;
import fr.rcrn.cogloop.ctrl.Teacher;
import fr.rcrn.cogloop.env.*;

import java.io.PrintWriter;
import java.util.*;
import java.util.concurrent.*;

/**
 * D1 : audit des cibles. Sources d'etats : EXPERT (le solveur en ligne agit) et POL2B (politique FULL 2b, graines s0..s1).
 * Sortie : results/d1_actions.csv.gz (une ligne par action bien formee de chaque etat distinct) ; agregats dans REPORT.
 * Usage : AuditMain seedFrom seedTo [maxNeeded=6]
 */
public final class AuditMain {
    static final long PROOF = 2_000_000, LABEL = 20_000;
    static final int CAP_STEPS = 150;

    public static void main(String[] a) throws Exception {
        int s0 = Integer.parseInt(a[0]), s1 = Integer.parseInt(a[1]); int maxNeeded = a.length > 2 ? Integer.parseInt(a[2]) : 6;
        List<Instance> inst = DiagIO.sets().get("VAL_ID").stream().filter(i -> i.nNeeded <= maxNeeded).toList();
        System.out.printf("VAL_ID nNeeded<=%d : %d instances%n", maxNeeded, inst.size());
        try (PrintWriter w = DiagIO.gz(DiagIO.OUT.resolve("d1_actions.csv.gz"))) {
            w.println("source;seed;instance;t;statehash;n;nNeeded;j;op;cls;labeled;value;vStar;vSolver;vOrig;feasible;proven;planFound;planTruncated;deadline;rankLegal;p;mu_term;chosen;needed;fresh");
            run("EXPERT", 0, null, inst, w);
            for (int s = s0; s <= s1; s++) { DiagNet net = DiagIO.model("2b", Arm.FULL, s); run("POL2B", s, net, inst, w); }
        }
    }

    static void run(String source, int seed, DiagNet net, List<Instance> inst, PrintWriter w) throws Exception {
        long t0 = System.currentTimeMillis();
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<List<String>>> fs = new ArrayList<>();
        for (Instance in : inst) fs.add(ex.submit(() -> episode(source, seed, net, in)));
        int rows = 0;
        for (var f : fs) for (String l : f.get()) { w.println(l); rows++; }
        ex.shutdown();
        w.flush();
        System.out.printf("%s s%d : %d lignes (%d s)%n", source, seed, rows, (System.currentTimeMillis() - t0) / 1000);
    }

    static List<String> episode(String source, int seed, DiagNet net, Instance in) {
        final List<String> rows = new ArrayList<>(); final Set<String> seen = new HashSet<>();
        final Statement st = in.statement(); final int[] cnt = {0};
        Agent ag;
        if (net == null) {
            ag = new Agent() {
                StepBuilder sb;
                @Override public String name() { return "EXPERT"; }
                @Override public void begin(Statement s, long sd) { sb = new StepBuilder(s, true); }
                @Override public Action act(Observation obs) {
                    Step step = sb.build(Blind.of(obs));
                    if (cnt[0]++ >= CAP_STEPS) return Action.WAIT;
                    String key = ExecState.fromView(st, obs.state()).key();
                    ActionAudit.State s = ActionAudit.audit(st, obs.state(), step, sb, PROOF, LABEL);
                    int idx = step.target == null ? firstValid(step) : step.expert;
                    emit(rows, source, seed, in, key, s, step, null, idx);
                    Action act = sb.decode(idx); sb.record(act); return act;
                }
            };
        } else {
            final PolicyAgent[] pa = new PolicyAgent[1];
            pa[0] = new PolicyAgent(net, "POL", (full, step, out, chosen) -> {
                if (cnt[0]++ >= CAP_STEPS) return -1;
                String key = ExecState.fromView(st, full.state()).key();
                if (!seen.add(key)) return -1;     // meme etat (action rejetee) : deja audite
                ActionAudit.State s = ActionAudit.audit(st, full.state(), step, pa[0].builder(), PROOF, LABEL);
                emit(rows, source, seed, in, key, s, step, out.logits.v, chosen);
                return -1;
            });
            ag = pa[0];
        }
        Episode.run(in.scenario, in.id, ag, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return rows;
    }

    /** 1 si la tache visee par l'action est dans la fermeture de l'objectif, 0 sinon, -1 pour WAIT. */
    static int taskNeeded(ActionAudit.State s, int j, int n) { if (j == 0) return -1; int x = j < 1 + 2 * n ? (j - 1) / 2 : j - 1 - 2 * n; return s.neededTask[x] ? 1 : 0; }
    /** Pour ABORT : 1 si la tache en cours n'a aucun progres (abandon sans perte) ; -1 sinon. */
    static int taskFresh(ActionAudit.State s, int j, int n) { if (j < 1 + 2 * n) return -1; return s.freshRunning[j - 1 - 2 * n] ? 1 : 0; }

    static int firstValid(Step s) { for (int j = 0; j < s.valid.length; j++) if (s.valid[j]) return j; return 0; }

    static void emit(List<String> rows, String source, int seed, Instance in, String key, ActionAudit.State s, Step step, double[] logits, int chosen) {
        int n = step.n, L = 1 + 3 * n;
        double[] p = null; int[] rank = new int[L];
        if (logits != null) {
            double mx = Double.NEGATIVE_INFINITY; for (int j = 0; j < L; j++) if (step.valid[j]) mx = Math.max(mx, logits[j]);
            double z = 0; p = new double[L];
            for (int j = 0; j < L; j++) if (step.valid[j]) { p[j] = Math.exp(logits[j] - mx); z += p[j]; }
            for (int j = 0; j < L; j++) p[j] /= z;
            // rang parmi les actions LEGALES (EQ/TOL/DESTR/UNPROVEN) par logit decroissant
            List<Integer> legal = new ArrayList<>();
            for (int j = 0; j < L; j++) if (s.candidates[j] && s.cls[j] != ActionAudit.Cls.ILLEGAL && step.valid[j]) legal.add(j);
            final double[] lg = logits;
            legal.sort((x, y) -> Double.compare(lg[y], lg[x]));
            for (int r = 0; r < legal.size(); r++) rank[legal.get(r)] = r + 1;
        }
        for (int j = 0; j < L; j++) {
            if (!s.candidates[j]) continue;
            String op = j == 0 ? "WAIT" : j < 1 + 2 * n ? "START" : "ABORT";
            double mu = Double.NaN;
            if (p != null && step.target != null && j >= 1 && step.valid[j] && step.target[j] == 0) mu = -Math.log(Math.max(1 - p[j], 1e-6));
            rows.add(String.format(Locale.ROOT, "%s;%d;%s;%d;%d;%d;%d;%d;%s;%s;%d;%d;%d;%d;%d;%d;%d;%d;%d;%d;%d;%s;%s;%d;%d;%d", source, seed, in.id, s.time, key.hashCode(), n, in.nNeeded, j, op, s.cls[j],
                    s.labeled[j] ? 1 : 0, s.value[j] == ActionAudit.INF ? -1 : s.value[j], s.vStar == ActionAudit.INF ? -1 : s.vStar, s.vSolver == ActionAudit.INF ? -1 : s.vSolver, s.vOrig == ActionAudit.INF ? -1 : s.vOrig,
                    s.feasible ? 1 : 0, s.proven ? 1 : 0, s.planFound ? 1 : 0, s.planTruncated ? 1 : 0, s.deadline, rank[j],
                    p == null ? "" : String.format(Locale.ROOT, "%.5f", p[j]), Double.isNaN(mu) ? "" : String.format(Locale.ROOT, "%.5f", mu), j == chosen ? 1 : 0, taskNeeded(s, j, n), taskFresh(s, j, n)));
        }
    }
}
