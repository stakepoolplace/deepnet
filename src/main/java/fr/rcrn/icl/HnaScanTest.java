package fr.rcrn.icl;

import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.util.Arrays;

public final class HnaScanTest {
    public static void main(String[] args) {
        var world = new HcmtWorld(0);
        var model = HnaScanPilot.model();
        var e = example(world, 0, 1);
        var swap = example(world, 2, 1);
        for (boolean carry : new boolean[]{true, false}) {
            Tape.reset();
            var a = HnaScanPilot.forward(model, e, carry);
            Tape.reset();
            var b = HnaScanPilot.forward(model, swap, carry);
            if (Arrays.equals(a.v, b.v) == carry) throw new AssertionError("Unexpected dependence on first word");
            model.params.zeroGrad();
            Tape.reset();
            Tape.backward(Ops.crossEntropy(HnaScanPilot.forward(model, e, carry), e.answer));
            double norm = 0;
            for (int i = 0; i < model.tokens.E.c; i++) norm += Math.abs(model.tokens.E.g[i]);
            if ((norm > 0) != carry) throw new AssertionError("Unexpected gradient path through first word");
        }
        System.out.println("HNA D5: first-word intervention and backward with both contracts passed");
    }

    private static HcmtWorld.Episode example(HcmtWorld world, int firstWord, int lastWord) {
        var b = world.new B();
        b.special(HcmtWorld.BOS);
        b.stateTok(0, 0);
        b.word(firstWord, -1);
        b.word(lastWord, -1);
        b.special(HcmtWorld.Q);
        return b.build(HcmtWorld.COMP, 0);
    }
}
