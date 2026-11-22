package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.*;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.Needs;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;

/**
 * D5 : entrainement des variantes (meme budget que MVP 2b : {@code Trainer.Config.v2b()}, memes donnees expertes, memes jeux), VALIDATION seulement.
 * Usage : DiagTrain train  VARIANT LABELMODE seedFrom seedTo tag      (VARIANT = DiagNet.Variant ; LABELMODE = TEACHER | VAL)
 *         DiagTrain evalref seedFrom seedTo                            (FULL 2b existants, meme harnais d'evaluation)
 * LABELMODE VAL = M_val (cible fondee sur la valeur, voir PREREGISTRATION amendement 2).
 */
public final class DiagTrain {
    static final long VAL_BUDGET = 5_000;

    /** M_val : remplace la cible par l'ensemble uniforme des actions legales de valeur optimale (hors « reversibles »), union des actions etiquetees ; repli sur la cible Teacher si une valeur n'est pas prouvee. */
    static void relabelValue(Statement st, StateView v, Step step, long budget) {
        if (step.target == null) return;
        int n = st.tasks().size(), L = 1 + 3 * n;
        ExecState cur = ExecState.fromView(st, v);
        Set<String> need = Needs.needed(st, v);
        int best = ActionAudit.INF; int[] val = new int[L]; boolean[] legal = new boolean[L];
        for (int j = 0; j < L; j++) {
            if (!step.valid[j]) continue;
            Action a;
            if (j == 0) a = Action.WAIT;
            else if (j < 1 + 2 * n) { int x = (j - 1) / 2, m = (j - 1) % 2; if (m >= st.tasks().get(x).modes().size()) continue; a = Action.start(st.tasks().get(x).id(), m); }
            else { int x = j - 1 - 2 * n; if (!cur.isRunning(x)) continue; a = Action.abort(st.tasks().get(x).id()); }
            int[] r = ActionAudit.value(cur, a, budget);
            if (r == null) continue;
            if (r[1] == 0) return;                // valeur non prouvee : on garde la cible Teacher
            legal[j] = true; val[j] = r[0]; best = Math.min(best, r[0]);
        }
        if (best == ActionAudit.INF) return;
        double[] tg = new double[L]; int c = 0;
        for (int j = 0; j < L; j++) {
            if (!legal[j]) continue;
            boolean eq = val[j] == best;
            if (eq && j >= 1) {
                int x = j < 1 + 2 * n ? (j - 1) / 2 : j - 1 - 2 * n;
                boolean noop = !need.contains(st.tasks().get(x).id());
                if (j >= 1 + 2 * n) { StateView.Running rr = v.runningOf(st.tasks().get(x).id()); if (rr != null && rr.remaining() == st.tasks().get(x).modes().get(rr.mode()).duration() + v.delays().getOrDefault(st.tasks().get(x).id(), 0)) noop = true; }
                if (noop) eq = false;
            }
            if (eq || step.target[j] > 0) { tg[j] = 1; c++; }
        }
        if (c == 0) return;
        for (int j = 0; j < L; j++) tg[j] /= c;
        step.target = tg;
    }

    static void label(Statement st, StateView v, StepBuilder sb, Step step, long budget, boolean valMode) {
        Teacher.label(st, v, sb, step, budget);
        if (valMode) relabelValue(st, v, step, VAL_BUDGET);
    }

    static List<Step> expert(Instance in, long budget, boolean valMode) {
        final List<Step> out = new ArrayList<>();
        Agent a = new Agent() {
            StepBuilder sb; Statement st;
            @Override public String name() { return "EXPERT"; }
            @Override public void begin(Statement s, long seed) { st = s; sb = new StepBuilder(s, true); }
            @Override public Action act(Observation obs) {
                Step step = sb.build(Blind.of(obs));
                if (out.size() >= Collector.MAX_STEPS) return Action.WAIT;
                label(st, obs.state(), sb, step, budget, valMode);
                out.add(step);
                int idx = step.target == null ? AuditMain.firstValid(step) : step.expert;
                Action act = sb.decode(idx); sb.record(act); return act;
            }
        };
        Episode.run(in.scenario, in.id, a, 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return out;
    }

    static List<Step> policy(Instance in, DiagNet net, long budget, boolean valMode) {
        final List<Step> out = new ArrayList<>(); final PolicyAgent[] pa = new PolicyAgent[1];
        pa[0] = new PolicyAgent(net, "DAGGER", (full, step, o, chosen) -> {
            if (out.size() < Collector.MAX_STEPS) { label(in.scenario.statement, full.state(), pa[0].builder(), step, budget, valMode); out.add(step); }
            return -1;
        });
        Episode.run(in.scenario, in.id, pa[0], 1L, Renderer.Paraphrases.TRAIN, 7001L);
        return out;
    }

    static Mat stepLoss(DiagNet.Out o, Step st, double lambdaHypo, double mu) {
        Mat ce = Ops.softCrossEntropyRows(o.logits, new double[][] {st.target});
        if (mu > 0) {
            int L = st.logits(); double[] mk = new double[L]; int cnt = 0;
            for (int j = 1; j < L; j++) if (st.valid[j] && st.target[j] == 0) { mk[j] = 1; cnt++; }
            if (cnt > 0) {
                Mat p = Ops.softmaxRows(o.logits);
                Mat one = new Mat(1, L); Arrays.fill(one.v, 1.0);
                Mat lq = Ops.logEps(Ops.sub(one, p), 1e-6);
                Mat mm = new Mat(1, L); System.arraycopy(mk, 0, mm.v, 0, L);
                ce = Ops.add(ce, Ops.scale(Ops.scale(Ops.sumAll(Ops.mul(lq, mm)), -1.0 / cnt), mu));
            }
        }
        if (lambdaHypo <= 0 || st.ready == null) return ce;
        return Ops.add(ce, Ops.scale(Ops.bceLogits(Ops.reshape(o.hypo, 1, 2 * st.n), st.ready), lambdaHypo));
    }

    static Mat episodeLoss(DiagNet net, List<Step> steps, Trainer.Config c) {
        DiagNet.Rec rec = null; Mat total = null; int k = 0;
        for (Step st : steps) {
            DiagNet.Out o = net.forward(st, rec); rec = o.next;
            if (st.target == null) continue;
            Mat l = stepLoss(o, st, c.lambdaHypo, c.mu);
            total = total == null ? l : Ops.add(total, l); k++;
        }
        return total == null ? null : Ops.scale(total, 1.0 / k);
    }

    static void epoch(DiagNet net, List<List<Step>> data, Random rnd, double lr, Trainer.Config c, PrintStream log, String tag, long t0) {
        List<Integer> order = new ArrayList<>(); for (int i = 0; i < data.size(); i++) order.add(i);
        Collections.shuffle(order, rnd);
        double lossSum = 0; int lossN = 0;
        for (int b = 0; b < order.size(); b += c.batch) {
            net.ps.zeroGrad(); int cnt = 0;
            for (int j = b; j < Math.min(order.size(), b + c.batch); j++) {
                Tape.reset();
                Mat l = episodeLoss(net, data.get(order.get(j)), c);
                if (l == null) continue;
                lossSum += l.scalar(); lossN++; cnt++;
                Tape.backward(l);
            }
            if (cnt == 0) continue;
            net.ps.scaleGrad(1.0 / cnt); net.ps.clipGlobalNorm(c.clip);
            if (!net.ps.allFinite()) throw new IllegalStateException("gradient non fini");
            net.ps.adamStep(lr);
        }
        Tape.reset();
        log.printf("%s perte=%.4f (%d s)%n", tag, lossSum / Math.max(1, lossN), (System.currentTimeMillis() - t0) / 1000);
    }

    static DiagNet train(DiagNet.Variant var, boolean valMode, long seed, List<List<Step>> expert, List<Instance> pool, Trainer.Config c, PrintStream log) {
        DiagNet net = new DiagNet(Arm.FULL, seed, c.d, c.hidden, c.rounds, c.slots, var);
        Random rnd = new Random(seed * 7919L + 13);
        List<List<Step>> data = new ArrayList<>(expert);
        long t0 = System.currentTimeMillis(); int ep = 0;
        for (int e = 0; e < c.epochs0; e++) epoch(net, data, rnd, c.lr0, c, log, "E0." + (ep++), t0);
        for (int r = 0; r < c.dagRounds; r++) {
            int added = 0;
            for (int j = 0; j < c.dagEpisodes; j++) {
                Instance in = pool.get(rnd.nextInt(pool.size()));
                List<Step> s = policy(in, net, c.labelBudget, valMode);
                if (!s.isEmpty()) { data.add(s); added++; }
            }
            log.printf("DAgger %d : +%d episodes%n", r + 1, added);
            for (int e = 0; e < c.epochsPerRound; e++) epoch(net, data, rnd, c.lr1, c, log, "R" + (r + 1) + "." + (ep++), t0);
        }
        return net;
    }

    static void save(DiagNet net, File f) throws IOException {
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(f)))) {
            List<double[]> snap = net.ps.snapshot(); o.writeInt(snap.size());
            for (double[] a : snap) { o.writeInt(a.length); for (double x : a) o.writeDouble(x); }
        }
    }

    static String evalModel(String tag, int seed, DiagNet net, Map<String, List<Instance>> sets) {
        StringBuilder sb = new StringBuilder();
        for (String set : List.of("VAL_ID", "VAL_CAL")) {
            List<Instance> inst = sets.get(set); int ok = 0, rej = 0, abo = 0, startAcc = 0, starts = 0;
            for (Instance in : inst) {
                EpisodeResult r = Episode.run(in.scenario, in.id, new PolicyAgent(net, "POL", null), 1L, Renderer.Paraphrases.TRAIN, 7001L);
                if (r.success()) ok++; rej += r.rejected(); abo += r.abortActions(); starts += r.startActions();
            }
            sb.append(String.format(Locale.ROOT, "%s;%d;%s;%d;%.4f;%.2f;%.2f;%.1f%n", tag, seed, set, inst.size(), (double) ok / inst.size(), (double) rej / inst.size(), (double) abo / inst.size(), (double) starts / inst.size()));
        }
        return sb.toString();
    }

    public static void main(String[] a) throws Exception {
        Path res = DiagIO.OUT; Files.createDirectories(res); Files.createDirectories(Paths.get("experiments/cogloop/diag/models"));
        String cmd = a[0];
        Map<String, List<Instance>> sets = DiagIO.sets();
        String header = "modele;graine;jeu;n;succes;rejets_ep;abandons_ep;starts_ep\n";
        if (cmd.equals("evalref")) {
            int s0 = Integer.parseInt(a[1]), s1 = Integer.parseInt(a[2]);
            StringBuilder sb = new StringBuilder(header);
            for (int s = s0; s <= s1; s++) sb.append(evalModel("FULL_2b_ref", s, DiagIO.model("2b", Arm.FULL, s), sets));
            Files.writeString(res.resolve("d5_eval_ref.csv"), sb.toString()); System.out.print(sb); return;
        }
        DiagNet.Variant var = DiagNet.Variant.valueOf(a[1]); boolean valMode = a[2].equals("VAL");
        int s0 = Integer.parseInt(a[3]), s1 = Integer.parseInt(a[4]); String tag = a[5];
        Map<String, List<Instance>> all = DataSets.all(); DataSets.addExtra2(all);
        List<Instance> pool = DataSets.trainPool(all);
        Trainer.Config cfg = Trainer.Config.v2b();
        long t0 = System.currentTimeMillis();
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<List<Step>>> fs = new ArrayList<>();
        for (Instance in : pool) fs.add(ex.submit(() -> expert(in, cfg.labelBudget, valMode)));
        List<List<Step>> data = new ArrayList<>(); int steps = 0;
        for (var f : fs) { List<Step> s = f.get(); data.add(s); steps += s.size(); }
        System.out.printf("donnees expertes (%s, valMode=%b) : %d episodes, %d pas (%d s)%n", tag, valMode, data.size(), steps, (System.currentTimeMillis() - t0) / 1000);
        List<Future<String>> ts = new ArrayList<>();
        for (int s = s0; s <= s1; s++) {
            final int seed = s;
            ts.add(ex.submit(() -> {
                try (PrintStream log = new PrintStream(new FileOutputStream(res.resolve("d5_train_" + tag + "_s" + seed + ".log").toFile()), true)) {
                    long t = System.currentTimeMillis();
                    DiagNet net = train(var, valMode, seed, data, pool, cfg, log);
                    save(net, new File("experiments/cogloop/diag/models/" + tag + "_s" + seed + ".bin"));
                    log.printf("TERMINE en %d s%n", (System.currentTimeMillis() - t) / 1000);
                    return evalModel(tag, seed, net, sets);
                }
            }));
        }
        StringBuilder sb = new StringBuilder(header);
        for (var f : ts) sb.append(f.get());
        ex.shutdown();
        Files.writeString(res.resolve("d5_eval_" + tag + ".csv"), sb.toString()); System.out.print(sb);
    }
}
