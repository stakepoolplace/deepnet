package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/** D4: consequences as training targets on completed units, with the same model and test-time inputs. */
public final class HnaFeedbackPilot {
    private enum Feedback { OBSERVED, COPY }
    private static final int PANEL = 192, BATCH = 8, UPDATES = 2400;

    static int[] consequences(HcmtWorld.Episode e) {
        int[] states = new int[e.fseq.length];
        int j = 0;
        for (int i = 2; i < e.tokens.length - 1; i++) {
            if (e.unitEnds[i] == 0) continue;
            if (j >= states.length || e.state[i] < 0)
                throw new IllegalArgumentException("Expected consequence after every completed word");
            states[j++] = e.state[i];
        }
        if (j != states.length) throw new IllegalArgumentException("Missing consequences");
        return states;
    }

    private static Mat outputs(Hna model, HcmtWorld.Episode e) {
        return model.forwardUnits(HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.WORD_ID), null).logits();
    }

    private static int prediction(Mat logits, int row) {
        return HcmtClosure.argmax(Ops.sliceRows(logits, row, row + 1));
    }

    private static int[] accuracy(Hna model, HcmtWorld world, HcmtWorld.Split split) {
        int finalHits = 0, intermediateHits = 0, count = 0;
        Random r = new Random(19001 + split.ordinal());
        for (int i = 0; i < PANEL; i++) {
            var e = HnaUnitPilot.sample(world, r, split);
            Tape.reset();
            Mat y = outputs(model, e);
            if (prediction(y, y.r - 1) == e.answer) finalHits++;
            int[] targets = consequences(e);
            for (int j = 0; j < targets.length; j++)
                if (prediction(y, j + 2) == targets[j]) intermediateHits++;
            count += targets.length;
        }
        return new int[]{finalHits, intermediateHits, count};
    }

    private static int order(Hna model, List<HnaUnitPilot.Pair> pairs) {
        int hits = 0;
        for (var pair : pairs) {
            Tape.reset();
            Mat a = outputs(model, pair.original());
            Tape.reset();
            Mat b = outputs(model, pair.reversed());
            if (prediction(a, a.r - 1) == pair.original().answer &&
                    prediction(b, b.r - 1) == pair.reversed().answer) hits++;
        }
        return hits;
    }

    public static void main(String[] args) {
        Feedback feedback = Feedback.valueOf(args[0]);
        var world = new HcmtWorld(0);
        var model = new Hna(new Hna.Config(3, 2, 16, 32, false, Hna.Exchange.FIXED), 1);
        var pairs = new ArrayList<HnaUnitPilot.Pair>();
        Random orderRandom = new Random(55309);
        while (pairs.size() < PANEL) {
            var e = HnaUnitPilot.sample(world, orderRandom, HcmtWorld.Split.VAL);
            if (world.heldBi[e.fseq[1]][e.fseq[0]]) continue;
            var pair = HnaUnitPilot.reverse(world, e);
            if (e.answer != pair.reversed().answer) pairs.add(pair);
        }
        var train = new Random(56101);
        System.out.println("feedback,updates,examples,n,train_hits,val_hits,combos_hits,struct_hits,order_pair_hits,val_consequence_hits,val_consequence_n");
        for (int step = 0; step <= UPDATES; step++) {
            if (step % 600 == 0) {
                int[] val = accuracy(model, world, HcmtWorld.Split.VAL);
                System.out.printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d%n", feedback, step, step * BATCH, PANEL,
                        accuracy(model, world, HcmtWorld.Split.TRAIN)[0], val[0],
                        accuracy(model, world, HcmtWorld.Split.TEST_COMBOS)[0],
                        accuracy(model, world, HcmtWorld.Split.TEST_STRUCT)[0],
                        order(model, pairs), val[1], val[2]);
            }
            if (step == UPDATES) break;
            model.params.zeroGrad();
            for (int i = 0; i < BATCH; i++) {
                var e = HnaUnitPilot.sample(world, train, HcmtWorld.Split.TRAIN);
                Tape.reset();
                Mat y = outputs(model, e);
                Mat answer = Ops.crossEntropy(Ops.sliceRows(y, y.r - 1, y.r), e.answer);
                int[] auxTargets = feedback == Feedback.OBSERVED ? consequences(e) : new int[]{e.x0, e.x0};
                Mat auxiliary = Ops.crossEntropyRows(Ops.sliceRows(y, 2, y.r - 1), auxTargets);
                Tape.backward(Ops.add(answer, auxiliary));
            }
            model.params.scaleGrad(1.0 / BATCH);
            model.params.clipGlobalNorm(1);
            model.params.adamStep(.001 * Math.min(1, (step + 1) / 100.0));
            if (!model.params.allFinite()) throw new ArithmeticException("Nonfinite parameters");
        }
        Tape.reset();
    }
}
