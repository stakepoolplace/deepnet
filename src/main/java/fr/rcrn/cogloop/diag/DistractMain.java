package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.GreedyAgent;
import fr.rcrn.cogloop.env.agent.SearchAgent;

import java.io.PrintWriter;
import java.util.*;
import java.util.concurrent.*;

/**
 * D3 : distracteurs a probleme utile constant. Usage : DistractMain version arm seedFrom seedTo set nInstances k1,k2,...
 * Sorties : results/d3_steps_<tag>.csv.gz (lecture A : rejeu force, une ligne par decision et par k>0 ; les valeurs k=0 sont sur la meme ligne),
 *           results/d3_runs_<tag>.csv (lecture B : succes en execution libre par k) ; results/d3_controls.csv (glouton/recherche + optimum).
 */
public final class DistractMain {
    /** Mesures d'un pas (k = 0 ou k > 0), sur les actions UTILES (taches d'origine). */
    static final class Rec {
        double[] u;                     // logits sur WAIT + START/ABORT des n0 taches d'origine (disposition 1+3*n0)
        boolean[] uvalid;
        double pStartU, pAbortU, pWait, pDist;
        String argmax;                  // WAIT | S:i:m | A:i | D:j (distracteur)
        double tanhSat, lnSat;
        double[][] h;                   // representation finale des taches d'origine (n0 x d)
    }

    static String name(int idx, int n, int n0) {
        if (idx == 0) return "WAIT";
        if (idx < 1 + 2 * n) { int j = idx - 1, x = j / 2; return x >= n0 ? "D:" + x : "S:" + x + ":" + (j % 2); }
        int x = idx - 1 - 2 * n; return x >= n0 ? "D:" + x : "A:" + x;
    }

    static Rec measure(Step st, DiagNet.Out out, int n0, int chosen) {
        int n = st.n, L = 1 + 3 * n; Rec r = new Rec();
        double mx = Double.NEGATIVE_INFINITY; for (int j = 0; j < L; j++) if (st.valid[j]) mx = Math.max(mx, out.logits.v[j]);
        double z = 0; double[] p = new double[L];
        for (int j = 0; j < L; j++) if (st.valid[j]) { p[j] = Math.exp(out.logits.v[j] - mx); z += p[j]; }
        r.u = new double[1 + 3 * n0]; r.uvalid = new boolean[1 + 3 * n0];
        r.u[0] = out.logits.v[0]; r.uvalid[0] = st.valid[0]; r.pWait = p[0] / z;
        for (int x = 0; x < n; x++) {
            for (int m = 0; m < 2; m++) { int j = 1 + 2 * x + m; double pj = p[j] / z; if (x < n0) { r.u[1 + 2 * x + m] = out.logits.v[j]; r.uvalid[1 + 2 * x + m] = st.valid[j]; r.pStartU += pj; } else r.pDist += pj; }
            int ja = 1 + 2 * n + x; double pa = p[ja] / z;
            if (x < n0) { r.u[1 + 2 * n0 + x] = out.logits.v[ja]; r.uvalid[1 + 2 * n0 + x] = st.valid[ja]; r.pAbortU += pa; } else r.pDist += pa;
        }
        r.argmax = name(chosen, n, n0);
        r.tanhSat = out.tanhSatRate(); r.lnSat = out.lnSatRate();
        int d = out.hFinal.c; r.h = new double[n0][d];
        for (int x = 0; x < n0; x++) System.arraycopy(out.hFinal.v, x * d, r.h[x], 0, d);
        return r;
    }

    static double cosDist(double[] a, double[] b) {
        double s = 0, na = 0, nb = 0; for (int i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return 1 - s / Math.max(1e-12, Math.sqrt(na * nb));
    }

    public static void main(String[] a) throws Exception {
        String ver = a[0]; Arm arm = Arm.valueOf(a[1]); int s0 = Integer.parseInt(a[2]), s1 = Integer.parseInt(a[3]); String set = a[4]; int ni = Integer.parseInt(a[5]);
        int[] ks = Arrays.stream(a[6].split(",")).mapToInt(Integer::parseInt).toArray();
        String tag = ver + "_" + arm + "_" + set + "_s" + s0 + "-" + s1;
        List<Instance> inst = DiagIO.sets().get(set); inst = inst.subList(0, Math.min(ni, inst.size()));
        final List<Instance> fi = inst;
        try (PrintWriter w = DiagIO.gz(DiagIO.OUT.resolve("d3_steps_" + tag + ".csv.gz")); PrintWriter r = DiagIO.txt(DiagIO.OUT.resolve("d3_runs_" + tag + ".csv"))) {
            w.println("model;seed;set;instance;k;i;n0;dlogit_mean;dlogit_max;pStartU0;pAbortU0;pWait0;pStartU;pAbortU;pWait;pDist;argmax0;argmax_k;same_argmax;tanhSat0;tanhSat;lnSat0;lnSat;drift_cos");
            r.println("model;seed;set;instance;k;n0;nTasks;success;rejected;steps;finish;deadline");
            for (int s = s0; s <= s1; s++) {
                DiagNet net = DiagIO.model(ver, arm, s);
                long t0 = System.currentTimeMillis();
                ExecutorService ex = Executors.newFixedThreadPool(3);
                List<Future<List<String>[]>> fs = new ArrayList<>();
                final int seed = s;
                for (Instance in : fi) fs.add(ex.submit(() -> one(ver + "_" + arm, set, seed, net, in, ks)));
                for (var f : fs) { var x = f.get(); x[0].forEach(w::println); x[1].forEach(r::println); }
                ex.shutdown(); w.flush(); r.flush();
                System.out.printf("D3 %s s%d (%d s)%n", tag, s, (System.currentTimeMillis() - t0) / 1000);
            }
        }
        if (a.length > 7 && a[7].equals("controls")) controls(set, fi, ks);
    }

    @SuppressWarnings("unchecked")
    static List<String>[] one(String model, String set, int seed, DiagNet net, Instance in, int[] ks) {
        List<String> steps = new ArrayList<>(), runs = new ArrayList<>();
        final int n0 = in.statement().tasks().size();
        // k = 0 : execution libre, on enregistre actions et mesures
        List<Rec> base = new ArrayList<>(); List<Action> acts = new ArrayList<>();
        PolicyAgent ag0 = new PolicyAgent(net, "POL", (full, st, out, ch) -> { base.add(measure(st, out, n0, ch)); return -1; });
        // actions effectivement jouees : recuperees du journal de l'episode
        EpisodeResult r0 = Episode.run(in.scenario, in.id, ag0, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        for (EpisodeResult.LogEntry le : r0.log()) acts.add(le.action());
        runs.add(String.format(Locale.ROOT, "%s;%d;%s;%s;0;%d;%d;%d;%d;%d;%d;%d", model, seed, set, in.id, n0, n0, r0.success() ? 1 : 0, r0.rejected(), r0.decisionSteps(), r0.finishTime(), r0.deadline()));
        for (int k : ks) {
            if (k == 0) continue;
            Scenario sc = Distract.add(in.scenario, k);
            // lecture A : rejeu force de la sequence de k = 0
            final int[] i = {0};
            final PolicyAgent[] pa = new PolicyAgent[1];
            pa[0] = new PolicyAgent(net, "POL", (full, st, out, ch) -> {
                int idx = i[0]++;
                int forced = -1;
                if (idx < acts.size()) forced = pa[0].builder().encode(acts.get(idx));
                if (idx < base.size()) {
                    Rec b = base.get(idx), c = measure(st, out, n0, ch);
                    double sd = 0, mxd = 0; int cnt = 0;
                    for (int j = 0; j < b.u.length; j++) if (b.uvalid[j] && c.uvalid[j]) { double dd = Math.abs(b.u[j] - c.u[j]); sd += dd; mxd = Math.max(mxd, dd); cnt++; }
                    double dr = 0; for (int x = 0; x < n0; x++) dr += cosDist(b.h[x], c.h[x]); dr /= n0;
                    steps.add(String.format(Locale.ROOT, "%s;%d;%s;%s;%d;%d;%d;%.5f;%.5f;%.5f;%.5f;%.5f;%.5f;%.5f;%.5f;%.5f;%s;%s;%d;%.5f;%.5f;%.5f;%.5f;%.5f", model, seed, set, in.id, k, idx, n0, cnt == 0 ? 0 : sd / cnt, mxd,
                            b.pStartU, b.pAbortU, b.pWait, c.pStartU, c.pAbortU, c.pWait, c.pDist, b.argmax, c.argmax, b.argmax.equals(c.argmax) ? 1 : 0, b.tanhSat, c.tanhSat, b.lnSat, c.lnSat, dr));
                }
                return forced;
            });
            Episode.run(sc, in.id, pa[0], 1L, Renderer.Paraphrases.TRAIN, 7001L);
            // lecture B : execution libre
            PolicyAgent free = new PolicyAgent(net, "POL", null);
            EpisodeResult rk = Episode.run(sc, in.id, free, 1L, Renderer.Paraphrases.TRAIN, 7001L);
            runs.add(String.format(Locale.ROOT, "%s;%d;%s;%s;%d;%d;%d;%d;%d;%d;%d;%d", model, seed, set, in.id, k, n0, n0 + k, rk.success() ? 1 : 0, rk.rejected(), rk.decisionSteps(), rk.finishTime(), rk.deadline()));
        }
        return new List[] { steps, runs };
    }

    /** Temoins : glouton et recherche B100 sous distracteurs + optimum du solveur exact (probleme utile constant). */
    static void controls(String set, List<Instance> inst, int[] ks) throws Exception {
        try (PrintWriter w = DiagIO.txt(DiagIO.OUT.resolve("d3_controls_" + set + ".csv"))) {
            w.println("set;instance;k;optimum_original;optimum_with_k;greedy_success;search100_success");
            for (Instance in : inst) for (int k : ks) {
                Scenario sc = Distract.add(in.scenario, k);
                ExactSolver.Result o = ExactSolver.solveHindsight(sc, 3_000_000);
                EpisodeResult g = Episode.run(sc, in.id, new GreedyAgent(), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                EpisodeResult b = Episode.run(sc, in.id, new SearchAgent(100), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                w.printf(Locale.ROOT, "%s;%s;%d;%d;%d;%d;%d%n", set, in.id, k, in.optimum, o.found ? o.finish : -1, g.success() ? 1 : 0, b.success() ? 1 : 0);
            }
        }
    }
}
