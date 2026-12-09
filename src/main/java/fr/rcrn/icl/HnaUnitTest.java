package fr.rcrn.icl;

import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.Arrays;
import java.util.Random;

public final class HnaUnitTest {
    private static void require(boolean invariant, String description) {
        if (!invariant) throw new AssertionError(description);
    }

    public static void main(String[] args) {
        var world = new HcmtWorld(0);
        var random = new Random(87);
        var model = new Hna(new Hna.Config(3, 2, 16, 32, false, Hna.Exchange.FIXED), 1);
        for (int i = 0; i < 96; i++) {
            var e = HnaUnitPilot.sample(world, random, HcmtWorld.Split.VAL);
            var pair = HnaUnitPilot.reverse(world, e);
            var restored = HnaUnitPilot.reverse(world, pair.reversed()).reversed();
            require(Arrays.equals(restored.tokens, e.tokens) &&
                    Arrays.equals(restored.unitEnds, e.unitEnds) &&
                    Arrays.equals(restored.wordIds, e.wordIds) &&
                    restored.answer == e.answer, "word swap must be an involution");
            var reversed = pair.reversed();
            var decoded = world.new B();
            decoded.special(HcmtWorld.BOS);
            decoded.stateTok(e.x0, e.x0);
            for (int pos = 2; pos < reversed.tokens.length - 1; pos++)
                if (reversed.unitEnds[pos] == 1) decoded.word(reversed.wordIds[pos], -1);
            decoded.special(HcmtWorld.Q);
            require(Arrays.equals(decoded.build(HcmtWorld.COMP, reversed.answer).tokens, reversed.tokens),
                    "reverse must preserve the exact lexical realizations");

            Tape.reset();
            var raw = model.forward(e.tokens, null).logits();
            var same = model.forwardUnits(HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.RAW), null).logits();
            require(Arrays.equals(raw.v, same.v), "raw forward path parity");
            var mean = HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.WORD_MEAN);
            var placebo = HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.MISALIGNED);
            var lexical = HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.WORD_ID);
            require(mean.r == 5 && placebo.r == 5 && lexical.r == 5, "compressed sequence counts");
            require(Arrays.equals(mean.copyOfRow(0), placebo.copyOfRow(0)) &&
                    Arrays.equals(mean.copyOfRow(1), placebo.copyOfRow(1)) &&
                    Arrays.equals(mean.copyOfRow(4), placebo.copyOfRow(4)) &&
                    !Arrays.equals(mean.copyOfRow(2), placebo.copyOfRow(2)), "boundary placebo changes content only");

            model.params.zeroGrad();
            Tape.reset();
            mean = HnaUnitPilot.units(model, e, HnaUnitPilot.Arm.WORD_MEAN);
            Tape.backward(Ops.sumAll(Ops.sliceRows(mean, 2, 3)));
            int end = 2;
            while (e.unitEnds[end] == 0) end++;
            double[] expected = new double[HcmtWorld.VOCAB];
            for (int k = 2; k <= end; k++) expected[e.tokens[k]] += 1.0 / (end - 1);
            for (int id = 0; id < expected.length; id++)
                for (int col = 0; col < mean.c; col++)
                    require(Math.abs(model.tokens.E.g[id * mean.c + col] - expected[id]) < 1e-14,
                            "pooling must distribute gradients only to segment tokens");
        }
        Tape.reset();
        System.out.println("HNA D3: 96 fixtures passed (swap, raw parity, lengths, placebo, gradients)");
    }
}
