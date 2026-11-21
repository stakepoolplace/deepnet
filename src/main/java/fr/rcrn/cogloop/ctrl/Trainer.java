package fr.rcrn.cogloop.ctrl;

import fr.rcrn.cogloop.env.Instance;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** Imitation du solveur en ligne + correctif d'exposition DAgger, entrainement par retropropagation a travers l'episode (BPTT complet). */
public final class Trainer {
    private Trainer() {}

    public static final class Config {
        public int d = 32, hidden = 48, rounds = 8, slots = 4;
        public int epochs0 = 10, dagRounds = 2, epochsPerRound = 5, dagEpisodes = 120, batch = 4;
        public double lr0 = 2e-3, lr1 = 1e-3, lambdaHypo = 0.3, clip = 1.0, mu = 0.0;
        public long labelBudget = 20_000;
        /** MVP 2b : K=12 tours, non-vraisemblance mu=0,5, 8 epoques puis 3 tours DAgger de 100 episodes x 3 epoques. */
        public static Config v2b() { Config c = new Config(); c.rounds = 12; c.mu = 0.5; c.epochs0 = 8; c.dagRounds = 3; c.dagEpisodes = 100; c.epochsPerRound = 3; return c; }
    }

    public static CtrlNet newNet(Arm arm, long seed, Config c) { return new CtrlNet(arm, seed, c.d, c.hidden, c.rounds, c.slots); }

    /** Une perte d'episode (moyenne sur les pas etiquetes) ; la retropropagation est faite par l'appelant. Retourne null si aucun pas. */
    public static Mat episodeLoss(CtrlNet net, List<Step> steps, double lambdaHypo, double[] stats) { return episodeLoss(net, steps, lambdaHypo, 0, stats); }

    public static Mat episodeLoss(CtrlNet net, List<Step> steps, double lambdaHypo, double mu, double[] stats) {
        CtrlNet.Rec rec = null;
        Mat total = null; int k = 0;
        for (Step st : steps) {
            CtrlNet.Out o = net.forward(st, rec);
            rec = o.next;
            if (st.target == null) continue;
            Mat l = net.stepLoss(o, st, lambdaHypo, mu);
            total = total == null ? l : Ops.add(total, l);
            k++;
            if (stats != null) {
                int arg = -1; for (int j = 0; j < o.logits.v.length; j++) if (arg < 0 || o.logits.v[j] > o.logits.v[arg]) arg = j;
                stats[0] += st.target[arg] > 0 ? 1 : 0; stats[1]++;
            }
        }
        return total == null ? null : Ops.scale(total, 1.0 / k);
    }

    public static CtrlNet train(Arm arm, long seed, List<List<Step>> expert, List<Instance> dagPool, Config c, PrintStream log) {
        CtrlNet net = newNet(arm, seed, c);
        Random rnd = new Random(seed * 7919L + 13);
        List<List<Step>> data = new ArrayList<>(expert);
        long t0 = System.currentTimeMillis();
        int ep = 0;
        for (int e = 0; e < c.epochs0; e++) epoch(net, data, rnd, c.lr0, c, log, "E0." + (ep++), t0);
        for (int r = 0; r < c.dagRounds; r++) {
            long tc = System.currentTimeMillis();
            int added = 0, stepsAdded = 0;
            for (int j = 0; j < c.dagEpisodes; j++) {
                Instance in = dagPool.get(rnd.nextInt(dagPool.size()));
                List<Step> s = Collector.policy(in, net, c.labelBudget);
                if (!s.isEmpty()) { data.add(s); added++; stepsAdded += s.size(); }
            }
            if (log != null) log.printf("[%s s%d] DAgger %d : +%d episodes, +%d pas (%d s)%n", arm, seed, r + 1, added, stepsAdded, (System.currentTimeMillis() - tc) / 1000);
            for (int e = 0; e < c.epochsPerRound; e++) epoch(net, data, rnd, c.lr1, c, log, "R" + (r + 1) + "." + (ep++), t0);
        }
        return net;
    }

    private static void epoch(CtrlNet net, List<List<Step>> data, Random rnd, double lr, Config c, PrintStream log, String tag, long t0) {
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < data.size(); i++) order.add(i);
        Collections.shuffle(order, rnd);
        double lossSum = 0; int lossN = 0; double[] st = new double[2];
        for (int b = 0; b < order.size(); b += c.batch) {
            net.ps.zeroGrad();
            int cnt = 0;
            for (int j = b; j < Math.min(order.size(), b + c.batch); j++) {
                Tape.reset();
                Mat l = episodeLoss(net, data.get(order.get(j)), c.lambdaHypo, c.mu, st);
                if (l == null) continue;
                lossSum += l.scalar(); lossN++; cnt++;
                Tape.backward(l);
            }
            if (cnt == 0) continue;
            net.ps.scaleGrad(1.0 / cnt);
            net.ps.clipGlobalNorm(c.clip);
            if (!net.ps.allFinite()) throw new IllegalStateException("gradient non fini");
            net.ps.adamStep(lr);
        }
        Tape.reset();
        if (log != null) log.printf("[%s s%s] %s perte=%.4f acc_pas=%.3f (%d s)%n", net.arm, "?", tag, lossSum / Math.max(1, lossN), st[0] / Math.max(1, st[1]), (System.currentTimeMillis() - t0) / 1000);
    }

    // ---- persistance (valeurs seulement) ----
    public static void save(CtrlNet net, File f) throws IOException {
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(f)))) {
            List<double[]> snap = net.ps.snapshot();
            o.writeInt(snap.size());
            for (double[] a : snap) { o.writeInt(a.length); for (double x : a) o.writeDouble(x); }
        }
    }
    public static void load(CtrlNet net, File f) throws IOException {
        try (DataInputStream i = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            int n = i.readInt(); List<double[]> snap = new ArrayList<>();
            for (int k = 0; k < n; k++) { double[] a = new double[i.readInt()]; for (int j = 0; j < a.length; j++) a[j] = i.readDouble(); snap.add(a); }
            net.ps.restore(snap);
        }
    }
}
