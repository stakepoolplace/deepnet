package fr.rcrn.icl;

import fr.rcrn.neural.Embedding;
import fr.rcrn.neural.Linear;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/** Controlled second-pass answer reuse for ASSOC and CTX. */
public final class HnaMonoPilot {
    enum Arm { ABSENT, ALWAYS, GATED }
    static final int PANEL = 96, UPDATES = 1200, BATCH = 8;
    private final Hna model;
    private final Embedding answerCodes;
    private final Linear gate;

    record Example(int[] observations, int target) {}
    record Pair(Example original, Example changed) {}
    private record Prediction(Mat first, Mat second, double gateValue) {}

    HnaMonoPilot(long seed) {
        model = new Hna(HnaReinject.N3, seed);
        Random random = new Random(seed * 179L + 53);
        answerCodes = new Embedding(model.params, "mono.answer.codes", HcmtWorld.NF, model.config.width(), random);
        gate = new Linear(model.params, "mono.gate", model.config.width(), 1, random);
    }

    private Prediction forward(int[] input, Arm arm) {
        Mat sequence = model.tokens.lookup(input);
        Hna.Output pass = model.forwardUnits(sequence, null);
        int last = sequence.r - 1;
        Mat first = Ops.sliceRows(pass.logits(), last, last + 1);
        Mat reused = new Mat(1, model.config.width());
        double applied = 0;
        if (arm != Arm.ABSENT) {
            reused = Ops.matmul(Ops.softmaxRows(first), answerCodes.E);
            applied = 1;
            if (arm == Arm.GATED) {
                Mat pooled = pass.groups()[0];
                for (int i = 1; i < pass.groups().length; i++) pooled = Ops.add(pooled, pass.groups()[i]);
                Mat features = Ops.scale(Ops.sliceRows(pooled, last, last + 1), 1.0 / pass.groups().length);
                Mat activity = Ops.sigmoid(gate.forward(features));
                reused = Ops.matmul(activity, reused);
                applied = activity.scalar();
            }
        }
        Mat reread = model.forwardUnits(Ops.concatRows(List.of(sequence, reused, model.tokens.lookup(HcmtWorld.Q))), null).logits();
        return new Prediction(first, Ops.sliceRows(reread, reread.r - 1, reread.r), applied);
    }

    static Example observe(HcmtWorld.Episode e) {
        var visible = new ArrayList<Integer>();
        for (int i = 0; i < e.tokens.length; i++) {
            if (e.unitEnds[i] != 1) continue;
            visible.add(e.wordIds[i] < 0 ? e.tokens[i] : e.wordIds[i]);
        }
        return new Example(visible.stream().mapToInt(Integer::intValue).toArray(), e.answer);
    }

    static Pair assocPair(HcmtWorld w, Random random) {
        Example original = observe(w.gen(random, HcmtWorld.Split.VAL, HcmtWorld.ASSOC));
        int[] changed = original.observations.clone();
        int qFunction = w.wordF[changed[changed.length - 2]];
        int replacement = (original.target + 1) % HcmtWorld.NF;
        for (int j = 1; j < changed.length - 2; j++) {
            if (j + 2 < changed.length && changed[j] < HcmtWorld.NW && changed[j + 1] < HcmtWorld.NW
                    && changed[j + 2] == HcmtWorld.SEP && w.wordF[changed[j]] == qFunction) {
                if (w.wordF[changed[j + 1]] != original.target) throw new IllegalStateException("Queried value misaligned");
                changed[j + 1] = w.fWords[replacement][0];
                return new Pair(original, new Example(changed, replacement));
            }
        }
        throw new IllegalStateException("Could not locate queried pair");
    }

    private void update(HcmtWorld w, String task, Arm arm, long seed, int step) {
        Random random = new Random(seed * 8171L + step * 13001L);
        model.params.zeroGrad();
        for (int i = 0; i < BATCH; i++) {
            var e = observe(w.gen(random, HcmtWorld.Split.TRAIN, task));
            Tape.reset();
            var pass = forward(e.observations, arm);
            Tape.backward(Ops.add(Ops.crossEntropy(pass.first, e.target), Ops.crossEntropy(pass.second, e.target)));
        }
        model.params.scaleGrad(1.0 / BATCH);
        model.params.clipGlobalNorm(1);
        model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
        if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private boolean correct(Example e, Arm arm) {
        Tape.reset();
        return HnaReinject.argmax(forward(e.observations, arm).second) == e.target;
    }

    private void report(HcmtWorld w, String task, Arm arm, long seed, PrintWriter out) {
        for (var split : new HcmtWorld.Split[]{HcmtWorld.Split.VAL, HcmtWorld.Split.TEST_STRUCT, HcmtWorld.Split.TEST_COMBOS}) {
            if (split == HcmtWorld.Split.TEST_COMBOS && task.equals(HcmtWorld.ASSOC)) continue;
            Random random = new Random(71041 + split.ordinal());
            int first = 0, second = 0;
            double gateSum = 0;
            long cpuStart = HnaReinjectPilot.CPU.getCurrentThreadCpuTime();
            for (int i = 0; i < PANEL; i++) {
                var e = observe(w.gen(random, split, task));
                Tape.reset();
                var pred = forward(e.observations, arm);
                if (HnaReinject.argmax(pred.first) == e.target) first++;
                if (HnaReinject.argmax(pred.second) == e.target) second++;
                gateSum += pred.gateValue;
            }
            out.printf(Locale.ROOT, "%s,%s,%d,%d,%s,%d,%d,%d,%.8f,%d%n", task, arm, w.seed, seed,
                    split, PANEL, first, second, gateSum / PANEL,
                    HnaReinjectPilot.CPU.getCurrentThreadCpuTime() - cpuStart);
        }
        int hits = 0;
        Random pairs = new Random(71787);
        for (int i = 0; i < PANEL; i++) {
            Pair pair;
            if (task.equals(HcmtWorld.ASSOC)) pair = assocPair(w, pairs);
            else {
                var pairEpisodes = w.contextPair(pairs, HcmtWorld.Split.VAL);
                pair = new Pair(observe(pairEpisodes[0]), observe(pairEpisodes[1]));
            }
            if (correct(pair.original, arm) && correct(pair.changed, arm)) hits++;
        }
        out.printf("%s,%s,%d,%d,PAIRED,%d,,%d,,%n", task, arm, w.seed, seed, PANEL, hits);
        Tape.reset();
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 6 || !List.of(HcmtWorld.ASSOC, HcmtWorld.CTX).contains(args[0]))
            throw new IllegalArgumentException("task arm world seed output classpath-signature");
        String task = args[0];
        Arm arm = Arm.valueOf(args[1]);
        var world = new HcmtWorld(Long.parseLong(args[2]));
        long seed = Long.parseLong(args[3]);
        Path output = Path.of(args[4]);
        Files.createDirectories(output);
        var net = new HnaMonoPilot(seed);
        String signature = String.join("/", "MONO", args[0], args[1], args[2], args[3], args[5], HnaReinject.N3.toString());
        int start = 0;
        for (int step = UPDATES; step >= 600; step -= 600) {
            Path file = output.resolve("state-" + step + ".bin");
            if (Files.exists(file)) {
                if (HnaReinjectState.load(file, signature, net.model.params) != step) throw new java.io.IOException("Unexpected step in " + file);
                start = step;
                break;
            }
        }
        for (int step = start; step < UPDATES; step++) {
            net.update(world, task, arm, seed, step);
            if ((step + 1) % 600 == 0) HnaReinjectState.save(output.resolve("state-" + (step + 1) + ".bin"), signature, net.model.params);
        }
        try (var report = new PrintWriter(Files.newBufferedWriter(output.resolve("mono.csv")))) {
            report.println("task,arm,world,seed,panel,n,first,second,mean_gate,cpu_ns");
            net.report(world, task, arm, seed, report);
            if (report.checkError()) throw new java.io.IOException("Could not write evaluation");
        }
    }
}
