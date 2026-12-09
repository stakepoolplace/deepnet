package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/** D3: access to units on COMP2, with a matched compression control. */
public final class HnaUnitPilot {
    enum Arm { RAW, MISALIGNED, WORD_MEAN, WORD_ID }
    private static final int PANEL = 192, BATCH = 8;
    private static final Hna.Config N3 = new Hna.Config(3, 2, 16, 32, false, Hna.Exchange.FIXED);

    record Pair(HcmtWorld.Episode original, HcmtWorld.Episode reversed) {}

    static Mat units(Hna model, HcmtWorld.Episode episode, Arm arm) {
        if (arm == Arm.RAW) return model.tokens.lookup(episode.tokens);
        if (arm == Arm.WORD_ID) {
            // COMP's structural tokens use IDs >= NL. Reuse 0..15 as arbitrary lexical IDs.
            int[] ids = episode.tokens.clone();
            int output = 0;
            for (int i = 0; i < ids.length; i++) {
                if (episode.unitEnds[i] != 1) continue;
                int word = episode.wordIds[i];
                ids[output++] = word < 0 ? episode.tokens[i] : word;
            }
            return model.tokens.lookup(Arrays.copyOf(ids, output));
        }
        int[] ends = episode.unitEnds;
        if (arm == Arm.MISALIGNED) {
            ends = ends.clone();
            for (int i = 2; i < ends.length - 2; i++) {
                if (ends[i] == 1) {
                    if (ends[i + 1] == 1) throw new IllegalArgumentException("Expected words of length >= 2");
                    ends[i] = 0;
                    ends[i + 1] = 1;
                    i++;
                }
            }
        }
        Mat embedded = model.tokens.lookup(episode.tokens);
        List<Mat> rows = new ArrayList<>();
        int start = 0;
        for (int i = 0; i < ends.length; i++) {
            if (ends[i] != 1) continue;
            rows.add(i == start ? Ops.sliceRows(embedded, i, i + 1) :
                     Ops.meanRows(Ops.sliceRows(embedded, start, i + 1)));
            start = i + 1;
        }
        if (start != ends.length) throw new IllegalArgumentException("Unterminated segment");
        return Ops.concatRows(rows);
    }

    static Mat answer(Hna model, HcmtWorld.Episode episode, Arm arm) {
        Mat logits = model.forwardUnits(units(model, episode, arm), null).logits();
        return Ops.sliceRows(logits, logits.r - 1, logits.r);
    }

    static HcmtWorld.Episode sample(HcmtWorld world, Random random, HcmtWorld.Split split) {
        for (int attempt = 0; attempt < 10000; attempt++) {
            var e = world.gen(random, split, HcmtWorld.COMP);
            if (split == HcmtWorld.Split.TEST_STRUCT || e.fseq.length == 2) return e;
        }
        throw new IllegalStateException("Could not sample two-word episode");
    }

    static Pair reverse(HcmtWorld world, HcmtWorld.Episode episode) {
        int f = episode.fseq[0], g = episode.fseq[1];
        int start = 2, middle = start;
        while (episode.unitEnds[middle] == 0) middle++;
        middle++;
        int end = episode.tokens.length - 1;
        var reversed = new HcmtWorld.Episode();
        reversed.tokens = swap(episode.tokens, start, middle, end);
        reversed.wordIds = swap(episode.wordIds, start, middle, end);
        reversed.unitEnds = swap(episode.unitEnds, start, middle, end);
        reversed.x0 = episode.x0;
        reversed.fseq = new int[] {g, f};
        reversed.answer = world.apply(f, world.apply(g, episode.x0));
        return new Pair(episode, reversed);
    }

    private static int[] swap(int[] values, int start, int middle, int end) {
        int[] result = values.clone();
        System.arraycopy(values, middle, result, start, end - middle);
        System.arraycopy(values, start, result, start + end - middle, middle - start);
        return result;
    }

    private static List<Pair> orderPanel(HcmtWorld world) {
        Random random = new Random(55309);
        List<Pair> result = new ArrayList<>();
        while (result.size() < PANEL) {
            var e = sample(world, random, HcmtWorld.Split.VAL);
            if (world.heldBi[e.fseq[1]][e.fseq[0]]) continue;
            Pair pair = reverse(world, e);
            if (e.answer != pair.reversed.answer) result.add(pair);
        }
        return result;
    }

    private static int predict(Hna model, HcmtWorld.Episode e, Arm arm) {
        Tape.reset();
        return HcmtClosure.argmax(answer(model, e, arm));
    }

    private static int accuracy(Hna model, HcmtWorld world, HcmtWorld.Split split, Arm arm) {
        Random random = new Random(19001 + split.ordinal());
        int hits = 0;
        for (int i = 0; i < PANEL; i++) {
            var e = sample(world, random, split);
            if (predict(model, e, arm) == e.answer) hits++;
        }
        return hits;
    }

    private static int accuracy(Hna model, List<Pair> panel, Arm arm) {
        int hits = 0;
        for (var pair : panel) {
            if (predict(model, pair.original, arm) == pair.original.answer &&
                    predict(model, pair.reversed, arm) == pair.reversed.answer) hits++;
        }
        return hits;
    }

    public static void main(String[] args) {
        if (args.length != 4) throw new IllegalArgumentException("arm world seed updates");
        Arm arm = Arm.valueOf(args[0]);
        long worldSeed = Long.parseLong(args[1]), seed = Long.parseLong(args[2]);
        int updates = Integer.parseInt(args[3]);
        if (updates < 0 || updates > 6000) throw new IllegalArgumentException("D3 budget bound");
        HcmtWorld world = new HcmtWorld(worldSeed);
        Hna model = new Hna(N3, seed);
        List<Pair> panel = orderPanel(world);
        Random train = new Random(56100 + 1009 * worldSeed + seed);
        System.out.println("arm,world,seed,parameters,updates,examples,n,train_hits,val_hits,combos_hits,struct_hits,order_pair_hits,cpu_ms,mean_positions_train,mean_tokens_train");
        var cpu = java.lang.management.ManagementFactory.getThreadMXBean();
        long start = cpu.getCurrentThreadCpuTime();
        long positions = 0, tokens = 0;
        for (int step = 0; step <= updates; step++) {
            if (step % 600 == 0 || step == updates) {
                int nExamples = step * BATCH;
                System.out.printf(Locale.ROOT, "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f%n",
                        arm, worldSeed, seed, model.params.count(), step, nExamples, PANEL,
                        accuracy(model, world, HcmtWorld.Split.TRAIN, arm),
                        accuracy(model, world, HcmtWorld.Split.VAL, arm),
                        accuracy(model, world, HcmtWorld.Split.TEST_COMBOS, arm),
                        accuracy(model, world, HcmtWorld.Split.TEST_STRUCT, arm),
                        accuracy(model, panel, arm), (cpu.getCurrentThreadCpuTime() - start) / 1_000_000,
                        positions / (double) nExamples, tokens / (double) nExamples);
            }
            if (step == updates) break;
            model.params.zeroGrad();
            for (int i = 0; i < BATCH; i++) {
                var e = sample(world, train, HcmtWorld.Split.TRAIN);
                Tape.reset();
                Mat units = units(model, e, arm);
                tokens += e.tokens.length;
                positions += units.r;
                Mat logits = model.forwardUnits(units, null).logits();
                Tape.backward(Ops.crossEntropy(Ops.sliceRows(logits, logits.r - 1, logits.r), e.answer));
            }
            model.params.scaleGrad(1.0 / BATCH);
            model.params.clipGlobalNorm(1);
            model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
            if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        }
        Tape.reset();
    }
}
