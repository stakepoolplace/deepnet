package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.Needs;

import java.io.PrintWriter;
import java.util.*;
import java.util.concurrent.*;

/**
 * D4 : premiere perte de faisabilite en execution libre. A chaque decision : V(s) puis V(s apres l'action choisie) (futur inconnu, solveur
 * exact corrige) ; la perte est ATTRIBUEE A L'ACTION ssi V(s+a) > V(s). Cause exclusive classee par {@link #classify}.
 * Usage : FirstLoss version seedFrom seedTo maxNeeded
 */
public final class FirstLoss {
    public enum Cause { ILLEGAL, ABORT_DESTRUCTEUR, STOCK_GASPILLE, RESSOURCE_BLOQUEE, MODE_LENT, ATTENTE_INDUE, MAUVAISE_PRIORITE, AUTRE }
    static final long PROOF = 2_000_000;

    /** Cause de la perte attribuee a l'action `a` depuis l'etat `cur` (ordre de priorite du pre-enregistrement). */
    public static Cause classify(Statement st, ExecState cur, Action a, Set<String> needed, boolean legal) {
        if (!legal) return Cause.ILLEGAL;
        int n = st.tasks().size();
        if (a.type() == ActionType.ABORT) return needed.contains(a.task()) ? Cause.ABORT_DESTRUCTEUR : Cause.AUTRE;
        if (a.type() == ActionType.WAIT) {
            for (int x = 0; x < n; x++) if (needed.contains(st.tasks().get(x).id()))
                for (int m = 0; m < st.tasks().get(x).modes().size(); m++) if (cur.startRejection(x, m) == null) return Cause.ATTENTE_INDUE;
            return Cause.AUTRE;
        }
        int x = st.taskIndex(a.task()); TaskSpec ts = st.tasks().get(x); Mode md = ts.modes().get(a.mode());
        int nS = st.stocks().size(), nR = st.resources().size();
        boolean isNeeded = needed.contains(a.task());
        if (!isNeeded) {
            for (int s = 0; s < nS; s++) if (ts.consumes()[s] > 0) return Cause.STOCK_GASPILLE;
            for (int r = 0; r < nR; r++) if (md.demand()[r] > 0) return Cause.RESSOURCE_BLOQUEE;
            return Cause.AUTRE;
        }
        for (int s = 0; s < nS; s++) {
            if (ts.consumes()[s] <= 0) continue;
            int after = cur.stockOf(s) - ts.consumes()[s], needOthers = 0, supply = after;
            for (int y = 0; y < n; y++) {
                if (y == x || cur.isDone(y) || cur.isVoid(y)) continue;
                TaskSpec ty = st.tasks().get(y);
                if (needed.contains(ty.id()) && !cur.isRunning(y)) needOthers += ty.consumes()[s];
                if ((cur.isRunning(y) || needed.contains(ty.id())) && ty.produces()[s] > 0) supply += ty.produces()[s];
            }
            if (needOthers > supply) return Cause.STOCK_GASPILLE;
        }
        for (int m = 0; m < ts.modes().size(); m++) if (m != a.mode() && ts.modes().get(m).duration() < md.duration() && cur.startRejection(x, m) == null) return Cause.MODE_LENT;
        return Cause.MAUVAISE_PRIORITE;
    }

    static final class Ep {
        String model; int seed; Instance in; boolean success; String status; int decisions, rejected, unproven;
        int firstDegIdx = -1, firstInfIdx = -1; Cause firstDegCause, firstInfCause; boolean firstDegPost, firstInfPost;
        boolean infeasibleAtStart; int exoInfIdx = -1; int rejectsBeforeInf;
    }

    public static void main(String[] a) throws Exception {
        String ver = a[0]; int s0 = Integer.parseInt(a[1]), s1 = Integer.parseInt(a[2]); int maxNeeded = Integer.parseInt(a[3]);
        List<Instance> inst = DiagIO.sets().get("VAL_ID").stream().filter(i -> i.nNeeded <= maxNeeded).toList();
        try (PrintWriter w = DiagIO.txt(DiagIO.OUT.resolve("d4_episodes_" + ver + ".csv"))) {
            w.println("model;seed;instance;nNeeded;n;success;status;decisions;rejected;unproven;infeasible_at_start;first_degrade_idx;first_degrade_cause;first_degrade_post_event;first_infeas_idx;first_infeas_cause;first_infeas_post_event;exo_infeasible_idx;rejects_before_infeas");
            for (int s = s0; s <= s1; s++) {
                DiagNet net = DiagIO.model(ver, Arm.FULL, s);
                long t0 = System.currentTimeMillis();
                ExecutorService ex = Executors.newFixedThreadPool(3);
                List<Future<Ep>> fs = new ArrayList<>();
                final int seed = s;
                for (Instance in : inst) fs.add(ex.submit(() -> episode(ver, seed, net, in)));
                for (var f : fs) {
                    Ep e = f.get();
                    w.printf(Locale.ROOT, "%s;%d;%s;%d;%d;%d;%s;%d;%d;%d;%d;%d;%s;%d;%d;%s;%d;%d;%d%n", e.model, e.seed, e.in.id, e.in.nNeeded, e.in.statement().tasks().size(), e.success ? 1 : 0, e.status, e.decisions, e.rejected, e.unproven,
                            e.infeasibleAtStart ? 1 : 0, e.firstDegIdx, e.firstDegCause, e.firstDegPost ? 1 : 0, e.firstInfIdx, e.firstInfCause, e.firstInfPost ? 1 : 0, e.exoInfIdx, e.rejectsBeforeInf);
                }
                ex.shutdown(); w.flush();
                System.out.printf("D4 v%s s%d (%d s)%n", ver, s, (System.currentTimeMillis() - t0) / 1000);
            }
        }
    }

    static Ep episode(String ver, int seed, DiagNet net, Instance in) {
        final Ep e = new Ep(); e.model = "FULL_" + ver; e.seed = seed; e.in = in;
        final Statement st = in.statement();
        final int[] idx = {0, 1000000, 0}; // decision, derniere decision avec evenement exogene, rejets cumules approx
        final PolicyAgent[] pa = new PolicyAgent[1];
        final Map<String, Integer> vmemo = new HashMap<>();
        pa[0] = new PolicyAgent(net, "POL", (full, step, out, chosen) -> {
            int i = idx[0]++;
            for (Event ev : full.events) if (ev.type.exogenous) idx[1] = i;
            ExecState cur = ExecState.fromView(st, full.state());
            if (e.firstInfIdx >= 0) return -1;      // deja perdu : on laisse l'episode finir sans resoudre davantage
            String key = cur.key();
            Integer v0o = vmemo.get(key);
            int v0;
            if (v0o == null) {
                ExactSolver.Result r = ExactSolverFix.solveOnline(cur, PROOF, true);
                if (r.truncated) { e.unproven++; v0 = -2; } else v0 = r.found ? r.finish : ActionAudit.INF;
                vmemo.put(key, v0);
            } else v0 = v0o;
            if (v0 == -2) return -1;
            if (v0 == ActionAudit.INF) {
                if (i == 0) e.infeasibleAtStart = true;
                else if (e.exoInfIdx < 0) e.exoInfIdx = i;       // infaisable sans perte attribuee a une action : evenement exogene ou perte non detectee
                return -1;
            }
            Action act = pa[0].builder().decode(chosen);
            int[] v1 = ActionAudit.value(cur, act, PROOF);
            boolean legal = v1 != null;
            if (!legal) { e.rejectsBeforeInf++; return -1; }
            if (v1[1] == 0) { e.unproven++; return -1; }
            if (v1[0] > v0) {
                Set<String> needed = Needs.needed(st, full.state());
                Cause c = classify(st, cur, act, needed, true);
                boolean post = i - idx[1] <= 5 && idx[1] != 1000000;
                if (e.firstDegIdx < 0) { e.firstDegIdx = i; e.firstDegCause = c; e.firstDegPost = post; }
                if (v1[0] == ActionAudit.INF) { e.firstInfIdx = i; e.firstInfCause = c; e.firstInfPost = post; }
            }
            return -1;
        });
        EpisodeResult r = Episode.run(in.scenario, in.id, pa[0], 1L, Renderer.Paraphrases.TRAIN, 7001L);
        e.success = r.success(); e.status = r.status(); e.decisions = r.decisionSteps(); e.rejected = r.rejected();
        return e;
    }
}
