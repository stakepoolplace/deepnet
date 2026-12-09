package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/** Bounded, paired development run. COMP consequences exist only in the supervision and scoring adapters. */
public final class HnaStatePilot {
    private static final int PANEL = 192, BATCH = 8, UPDATES = 2400;
    private static final Hna.Config N3 = new Hna.Config(3, 2, 16, 32, false, Hna.Exchange.FIXED);

    record Panel(List<HcmtWorld.Episode> val, List<HcmtWorld.Episode> combos,
                 List<HcmtWorld.Episode> longSeq, List<HnaUnitPilot.Pair> order) {}

    private static List<HcmtWorld.Episode> sample(HcmtWorld world, HcmtWorld.Split split) {
        Random random = new Random(19001 + split.ordinal());
        var result = new ArrayList<HcmtWorld.Episode>();
        for (int i = 0; i < PANEL; i++) result.add(HnaUnitPilot.sample(world, random, split));
        return result;
    }

    private static Panel panel(HcmtWorld world) {
        Random random = new Random(55309);
        var pairs = new ArrayList<HnaUnitPilot.Pair>();
        for (int attempts = 0; pairs.size() < PANEL && attempts < 10000; attempts++) {
            var e = HnaUnitPilot.sample(world, random, HcmtWorld.Split.VAL);
            if (world.heldBi[e.fseq[1]][e.fseq[0]]) continue;
            var pair = HnaUnitPilot.reverse(world, e);
            if (pair.original().answer != pair.reversed().answer) pairs.add(pair);
        }
        if (pairs.size() != PANEL) throw new IllegalStateException("Insufficient order pairs");
        return new Panel(sample(world, HcmtWorld.Split.VAL), sample(world, HcmtWorld.Split.TEST_COMBOS),
                sample(world, HcmtWorld.Split.TEST_STRUCT), pairs);
    }

    private static int predict(Hna model, HcmtWorld.Episode e, HnaStateScan.Interface bridge,
                               HnaStateScan.Words words) {
        Tape.reset();
        return predict(HnaStateScan.forward(model, HnaStateScan.input(e, words), bridge).getLast());
    }

    private static int predict(Mat scores) {
        return HnaStateScan.argmax(scores, scores.c);
    }

    private static long hits(Hna model, List<HcmtWorld.Episode> episodes, HnaStateScan.Interface bridge,
                             HnaStateScan.Words words) {
        return episodes.stream().filter(e -> predict(model, e, bridge, words) == e.answer).count();
    }

    private static int exhaustiveTransitions(Hna model, HcmtWorld world, HnaStateScan.Words words) {
        int hits = 0;
        for (int word = 0; word < HcmtWorld.NW; word++) {
            int[] lexical = words == HnaStateScan.Words.ID ? new int[]{word} : world.words[word];
            for (int state = 0; state < HcmtWorld.NS; state++) {
                Tape.reset();
                if (predict(HnaStateScan.single(model, state, lexical)) == world.apply(world.wordF[word], state))
                    hits++;
            }
        }
        return hits;
    }

    private static int oracleLast(Hna model, List<HcmtWorld.Episode> episodes, HnaStateScan.Words words) {
        int hits = 0;
        for (var e : episodes) {
            var input = HnaStateScan.input(e, words);
            int[] states = HnaFeedbackPilot.consequences(e);
            Tape.reset();
            if (predict(HnaStateScan.single(model, states[states.length - 2], input.words().getLast())) == e.answer)
                hits++;
        }
        return hits;
    }

    private static void evaluate(Hna model, HcmtWorld world, long seed, HnaStateScan.Interface bridge,
                                 HnaStateScan.Words words, Panel panel, int step, long cpuNanos) {
        long order = panel.order.stream().filter(p ->
                predict(model, p.original(), bridge, words) == p.original().answer &&
                predict(model, p.reversed(), bridge, words) == p.reversed().answer).count();
        System.out.printf(Locale.ROOT, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n",
                words, bridge, world.seed, seed, model.params.count(), step, step * BATCH, PANEL,
                hits(model, panel.val, bridge, words), hits(model, panel.combos, bridge, words),
                hits(model, panel.longSeq, bridge, words), order, exhaustiveTransitions(model, world, words),
                HcmtWorld.NW * HcmtWorld.NS,
                hits(model, panel.longSeq, HnaStateScan.Interface.HARD_STATE, words),
                oracleLast(model, panel.longSeq, words), cpuNanos / 1_000_000);
    }

    public static void main(String[] args) {
        if (args.length != 4) throw new IllegalArgumentException("ID|LETTERS LATENT|SOFT_STATE world seed");
        var words = HnaStateScan.Words.valueOf(args[0]);
        var bridge = HnaStateScan.Interface.valueOf(args[1]);
        if (bridge == HnaStateScan.Interface.HARD_STATE)
            throw new IllegalArgumentException("Hard state is an inference-only diagnostic");
        HcmtWorld world = new HcmtWorld(Long.parseLong(args[2]));
        long seed = Long.parseLong(args[3]);
        Hna model = new Hna(N3, seed);
        Panel panel = panel(world);
        Random train = new Random(56100 + 1009 * world.seed + seed);
        var cpu = java.lang.management.ManagementFactory.getThreadMXBean();
        long trainingNanos = 0;
        System.out.println("words,bridge,world,seed,parameters,updates,examples,n,val_hits,combos_hits,struct_hits,order_pair_hits,transition_hits,transition_n,hard_struct_hits,oracle_last_struct_hits,train_cpu_ms");
        for (int step = 0; step <= UPDATES; step++) {
            if (step % 600 == 0) evaluate(model, world, seed, bridge, words, panel, step, trainingNanos);
            if (step == UPDATES) break;
            long start = cpu.getCurrentThreadCpuTime();
            model.params.zeroGrad();
            for (int i = 0; i < BATCH; i++) {
                var e = HnaUnitPilot.sample(world, train, HcmtWorld.Split.TRAIN);
                Tape.reset();
                List<Mat> outputs = HnaStateScan.forward(model, HnaStateScan.input(e, words), bridge);
                var loss = Ops.add(Ops.crossEntropy(outputs.getLast(), e.answer),
                        Ops.crossEntropy(outputs.getFirst(), HnaFeedbackPilot.consequences(e)[0]));
                Tape.backward(loss);
            }
            model.params.scaleGrad(1.0 / BATCH);
            model.params.clipGlobalNorm(1);
            model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
            if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
            trainingNanos += cpu.getCurrentThreadCpuTime() - start;
        }
        Tape.reset();
    }
}
