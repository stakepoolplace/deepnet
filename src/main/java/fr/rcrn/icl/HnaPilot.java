package fr.rcrn.icl;

import fr.rcrn.neural.Embedding;
import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.ParamStore;
import fr.rcrn.neural.ad.Tape;

import java.util.Locale;
import java.util.Random;

/** Bounded, answer-only development runner. Same episode stream and evaluation panels across arms. */
public final class HnaPilot {
    private static final int WIDTH = 16, HIDDEN = 32, BATCH = 8, PANEL = 96;
    private interface Forward { Mat answer(HcmtWorld.Episode episode); }
    private record Model(ParamStore params, Forward forward) {}

    private static Model hna(Hna.Config config, long seed) {
        Hna hna = new Hna(config, seed);
        return new Model(hna.params, episode -> {
            Mat logits = hna.forward(episode.tokens, null).logits();
            return Ops.sliceRows(logits, logits.r - 1, logits.r);
        });
    }

    private static Model model(String arm, long seed) {
        var no = Hna.Exchange.NONE;
        var fixed = Hna.Exchange.FIXED;
        var learned = Hna.Exchange.LEARNED;
        return switch (arm) {
            case "N2" -> hna(new Hna.Config(1, 2, WIDTH, HIDDEN, true, no), seed);
            case "N3" -> hna(new Hna.Config(3, 2, WIDTH, HIDDEN, false, fixed), seed);
            case "N3S" -> hna(new Hna.Config(3, 2, WIDTH, HIDDEN, true, fixed), seed);
            case "N4" -> hna(new Hna.Config(3, 2, WIDTH, HIDDEN, false, learned), seed);
            case "N0" -> dense(seed);
            case "N1" -> flat(seed);
            case "N6F" -> hcmt(seed, "FIXED");
            case "N6P" -> hcmt(seed, "PROVIDED");
            default -> throw new IllegalArgumentException("Unknown architecture");
        };
    }

    private static Model dense(long seed) {
        // Fixed right padding, declared horizon. COMP/ASSOC/CTX long panels fit in 128 tokens.
        int max = 128, width = 8;
        var params = new ParamStore();
        Random random = new Random(seed);
        Embedding tokens = new Embedding(params, "tokens", HcmtWorld.VOCAB + 1, width, random);
        Mlp dense = new Mlp(params, "dense", max * width, 10, HcmtWorld.NF, random);
        return new Model(params, episode -> {
            int[] input = episode.tokens;
            if (input.length > max) throw new IllegalArgumentException("Dense horizon exceeded");
            int[] padded = new int[max];
            java.util.Arrays.fill(padded, HcmtWorld.VOCAB);
            System.arraycopy(input, 0, padded, 0, input.length);
            return dense.forward(Ops.reshape(tokens.lookup(padded), 1, max * width));
        });
    }

    private static Model flat(long seed) {
        var params = new ParamStore();
        Random r = new Random(seed);
        Embedding tokens = new Embedding(params, "tokens", HcmtWorld.VOCAB, Hcmt.D, r);
        Hcmt.Stack stack = new Hcmt.Stack(params, "flat", Hcmt.Pos.REL, 1, 32, r);
        var answer = new fr.rcrn.neural.Linear(params, "answer", Hcmt.D, HcmtWorld.NF, r);
        return new Model(params, episode -> answer.forward(Ops.sliceRows(
                stack.fwd(tokens.lookup(episode.tokens), 0), episode.tokens.length - 1, episode.tokens.length)));
    }

    private static Model hcmt(long seed, String boundaries) {
        Hcmt model = HcmtRun.make("H3+local+nocpt", boundaries, seed);
        return new Model(model.ps, e -> model.fwd(HcmtRun.toIn(e), null, null).ans);
    }

    private static HcmtWorld.Episode episode(HcmtWorld world, Random random, String kind, HcmtWorld.Split split) {
        boolean fixedLength = kind.equals("COMP1") || kind.equals("COMP2");
        if (!fixedLength) return world.gen(random, split, kind);
        if (split == HcmtWorld.Split.TEST_STRUCT) return world.gen(random, split, "COMP");
        int length = kind.equals("COMP1") ? 1 : 2;
        HcmtWorld.Episode e;
        do {
            e = world.gen(random, split, "COMP");
        } while (e.fseq.length != length);
        return e;
    }

    private static double accuracy(Model model, HcmtWorld world, String kind, HcmtWorld.Split split) {
        Random random = new Random(19001 + split.ordinal());
        int correct = 0;
        for (int i = 0; i < PANEL; i++) {
            var episode = episode(world, random, kind, split);
            Tape.reset();
            if (HcmtClosure.argmax(model.forward.answer(episode)) == episode.answer) correct++;
        }
        Tape.reset();
        return correct / (double) PANEL;
    }

    private static double orderPairs(Model model, HcmtWorld world) {
        Random random = new Random(55309);
        int valid = 0, correct = 0;
        while (valid < PANEL) {
            var a = episode(world, random, "COMP2", HcmtWorld.Split.VAL);
            int f = a.fseq[0], g = a.fseq[1];
            if (world.heldBi[g][f]) continue;
            int reversedAnswer = world.apply(f, world.apply(g, a.x0));
            if (a.answer == reversedAnswer) continue;
            int start = 2, mid = start, end = a.tokens.length - 1;
            while (a.unitEnds[mid] == 0) mid++;
            mid++;
            var b = new HcmtWorld.Episode();
            b.tokens = a.tokens.clone();
            System.arraycopy(a.tokens, mid, b.tokens, start, end - mid);
            System.arraycopy(a.tokens, start, b.tokens, start + end - mid, mid - start);
            Tape.reset();
            int original = HcmtClosure.argmax(model.forward.answer(a));
            Tape.reset();
            int reversed = HcmtClosure.argmax(model.forward.answer(b));
            if (original == a.answer && reversed == reversedAnswer) correct++;
            valid++;
        }
        Tape.reset();
        return correct / (double) valid;
    }

    public static void main(String[] args) {
        if (args.length != 5) throw new IllegalArgumentException("arm COMP|COMP1|COMP2|ASSOC|CTX world seed updates");
        String arm = args[0], kind = args[1];
        if (!java.util.Set.of("COMP", "COMP1", "COMP2", "ASSOC", "CTX").contains(kind)) throw new IllegalArgumentException("Unknown task");
        long worldSeed = Long.parseLong(args[2]), seed = Long.parseLong(args[3]);
        int updates = Integer.parseInt(args[4]);
        if (kind.equals("COMP2") && arm.startsWith("N6")) throw new IllegalArgumentException("COMP2 order probe expects token-only models");
        if (updates < 0 || updates > 12000) throw new IllegalArgumentException("Development bound exceeded");
        HcmtWorld world = new HcmtWorld(worldSeed);
        Model model = model(arm, seed);
        Random train = new Random(56100 + 1009 * worldSeed + seed);
        System.out.printf("arm,task,world,seed,parameters,update,examples,trainDiagnostic,val,testStruct,elapsedMs,orderPair%n");
        long start = System.nanoTime();
        for (int step = 0; step <= updates; step++) {
            if (step % 300 == 0 || step == updates) {
                System.out.printf(Locale.ROOT, "%s,%s,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f,%d,%.6f%n",
                        arm, kind, worldSeed, seed, model.params.count(), step, step * BATCH,
                        accuracy(model, world, kind, HcmtWorld.Split.TRAIN),
                        accuracy(model, world, kind, HcmtWorld.Split.VAL),
                        accuracy(model, world, kind, HcmtWorld.Split.TEST_STRUCT),
                        (System.nanoTime() - start) / 1_000_000,
                        kind.equals("COMP2") ? orderPairs(model, world) : Double.NaN);
            }
            if (step == updates) break;
            model.params.zeroGrad();
            for (int b = 0; b < BATCH; b++) {
                var episode = episode(world, train, kind, HcmtWorld.Split.TRAIN);
                Tape.reset();
                Tape.backward(Ops.crossEntropy(model.forward.answer(episode), episode.answer));
            }
            model.params.scaleGrad(1.0 / BATCH);
            model.params.clipGlobalNorm(1);
            model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
            if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters after " + (step + 1));
        }
    }
}
