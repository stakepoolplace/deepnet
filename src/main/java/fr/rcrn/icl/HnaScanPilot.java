package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** D5: use the same homogeneous groups as a transformation shared across word positions. */
public final class HnaScanPilot {
    private static final int PANEL = 192, BATCH = 8, UPDATES = 2400;

    static Hna model() {
        return new Hna(new Hna.Config(3, 2, 16, 32, false, Hna.Exchange.FIXED), 1);
    }

    static Mat forward(Hna model, HcmtWorld.Episode e, boolean carry) {
        return forward(model, e, carry, null);
    }

    private static Mat forward(Hna model, HcmtWorld.Episode e, boolean carry, List<Mat> wordOutputs) {
        Mat words = HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.WORD_ID);
        Mat initial = Ops.sliceRows(words, 1, 2);
        Mat state = initial;
        Mat answer = null;
        for (int j = 2; j < words.r - 1; j++) {
            Mat input = Ops.concatRows(List.of(carry ? state : initial, Ops.sliceRows(words, j, j + 1)));
            Hna.Output step = model.forwardUnits(input, null);
            Mat[] groups = step.groups();
            Mat sum = Ops.sliceRows(groups[0], 1, 2);
            for (int i = 1; i < groups.length; i++) sum = Ops.add(sum, Ops.sliceRows(groups[i], 1, 2));
            state = Ops.scale(sum, 1.0 / groups.length);
            answer = Ops.sliceRows(step.logits(), 1, 2);
            if (wordOutputs != null) wordOutputs.add(answer);
        }
        if (answer == null) throw new IllegalArgumentException("Expected a sequence of words");
        return answer;
    }

    static int predict(Hna model, HcmtWorld.Episode e, boolean carry) {
        Tape.reset();
        return HcmtClosure.argmax(forward(model, e, carry));
    }

    private static int score(Hna model, HcmtWorld w, HcmtWorld.Split split, boolean carry) {
        Random random = new Random(19001 + split.ordinal());
        int hits = 0;
        for (int i = 0; i < PANEL; i++) {
            var e = HnaUnitPilot.sample(w, random, split);
            if (predict(model, e, carry) == e.answer) hits++;
        }
        return hits;
    }

    private static int score(Hna model, List<HnaUnitPilot.Pair> pairs, boolean carry) {
        int hits = 0;
        for (var pair : pairs)
            if (predict(model, pair.original(), carry) == pair.original().answer &&
                    predict(model, pair.reversed(), carry) == pair.reversed().answer) hits++;
        return hits;
    }

    public static void main(String[] args) {
        if (args.length != 1 || !List.of("SCAN", "RESET", "SCAN_COPY", "SCAN_OBSERVED").contains(args[0]))
            throw new IllegalArgumentException("Expected SCAN, RESET, SCAN_COPY or SCAN_OBSERVED");
        boolean carry = !args[0].equals("RESET");
        boolean supervised = args[0].startsWith("SCAN_");
        Hna model = model();
        HcmtWorld w = new HcmtWorld(0);
        Random train = new Random(56101), order = new Random(55309);
        var pairs = new ArrayList<HnaUnitPilot.Pair>();
        while (pairs.size() < PANEL) {
            var e = HnaUnitPilot.sample(w, order, HcmtWorld.Split.VAL);
            if (w.heldBi[e.fseq[1]][e.fseq[0]]) continue;
            var pair = HnaUnitPilot.reverse(w, e);
            if (e.answer != pair.reversed().answer) pairs.add(pair);
        }
        var cpu = java.lang.management.ManagementFactory.getThreadMXBean();
        long start = cpu.getCurrentThreadCpuTime();
        System.out.println("arm,updates,examples,n,train_hits,val_hits,combos_hits,struct_hits,order_pair_hits,cpu_ms");
        for (int step = 0; step <= UPDATES; step++) {
            if (step % 600 == 0) {
                System.out.printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d%n", args[0], step, step * BATCH, PANEL,
                        score(model, w, HcmtWorld.Split.TRAIN, carry),
                        score(model, w, HcmtWorld.Split.VAL, carry),
                        score(model, w, HcmtWorld.Split.TEST_COMBOS, carry),
                        score(model, w, HcmtWorld.Split.TEST_STRUCT, carry),
                        score(model, pairs, carry), (cpu.getCurrentThreadCpuTime() - start) / 1_000_000);
            }
            if (step == UPDATES) break;
            model.params.zeroGrad();
            for (int i = 0; i < BATCH; i++) {
                var e = HnaUnitPilot.sample(w, train, HcmtWorld.Split.TRAIN);
                Tape.reset();
                List<Mat> outputs = supervised ? new ArrayList<>() : null;
                Mat loss = Ops.crossEntropy(forward(model, e, carry, outputs), e.answer);
                if (supervised) {
                    int target = args[0].equals("SCAN_COPY") ? e.x0 : HnaFeedbackPilot.consequences(e)[0];
                    loss = Ops.add(loss, Ops.crossEntropy(outputs.getFirst(), target));
                }
                Tape.backward(loss);
            }
            model.params.scaleGrad(1.0 / BATCH);
            model.params.clipGlobalNorm(1);
            model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
            if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        }
        Tape.reset();
    }
}
