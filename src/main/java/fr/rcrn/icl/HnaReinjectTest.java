package fr.rcrn.icl;

import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Tape;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;

public final class HnaReinjectTest {
    public static void main(String[] args) throws Exception {
        var world = new HcmtWorld(31101);
        var net = new HnaReinject(HnaReinject.Train.R0, 7);
        var e = HnaReinject.example(world, 0, new int[] {0, 1, 2, 3});
        for (var run : new HnaReinject.Run[]{HnaReinject.Run.NATIVE, HnaReinject.Run.R2}) {
            int[] predictions = net.autonomous(e.input(), run);
            var poisoned = new HnaReinject.Example(e.input(), new int[]{99}, -1);
            if (!Arrays.equals(predictions, net.autonomous(poisoned.input(), run)))
                throw new AssertionError("Training labels influenced autonomous evaluation");
        }
        try {
            net.autonomous(e.input(), HnaReinject.Run.R4);
            throw new AssertionError("Oracle accepted by the autonomous API");
        } catch (IllegalArgumentException expected) { }
        try {
            new HnaStateScan.Input(HcmtWorld.TOK_STATE, java.util.List.of(new int[] {HcmtWorld.TOK_STATE + 1}));
            throw new AssertionError("Illegal letters were accepted");
        } catch (IllegalArgumentException expected) { }
        var a = HnaReinject.orderPair(world, new Random(111), 100);
        int[] x = a.original().truth(), y = a.swapped().truth();
        if (x[99] == y[99]) throw new AssertionError("Order pair does not discriminate");
        // R5's probe backpropagates into the producer's first-word-only embedding; its matched probe does not.
        for (var arm : new HnaReinject.Train[]{HnaReinject.Train.R5, HnaReinject.Train.R0P}) {
            var probe = new HnaReinject(arm, 13);
            var observed = new HnaStateScan.Input(HcmtWorld.TOK_STATE, java.util.List.of(new int[]{0}, new int[]{1}));
            Tape.reset();
            var step = HnaStateScan.transition(probe.model, probe.code(0), observed.words().getFirst());
            var state = arm == HnaReinject.Train.R5 ? step.latent() : probe.code(1);
            Tape.backward(Ops.crossEntropy(HnaStateScan.transition(probe.model, state, new int[] {2}).logits(), 1));
            if ((Arrays.stream(probe.model.tokens.E.g, 0, 16).anyMatch(v -> v != 0)) != (arm == HnaReinject.Train.R5))
                throw new AssertionError("Unexpected compatibility gradient contract in " + arm);
        }
        Path aPath = Files.createTempFile("hna-a", ".bin"), bPath = Files.createTempFile("hna-b", ".bin");
        try {
            HnaReinjectPilot.update(net, world, 7, 0);
            HnaReinjectState.save(aPath, "fixture", net.model.params);
            var restored = new HnaReinject(HnaReinject.Train.R0, 99);
            if (HnaReinjectState.load(aPath, "fixture", restored.model.params) != 1) throw new AssertionError("Lost clock");
            HnaReinjectPilot.update(net, world, 7, 1);
            HnaReinjectPilot.update(restored, world, 7, 1);
            HnaReinjectState.save(aPath, "fixture", net.model.params);
            HnaReinjectState.save(bPath, "fixture", restored.model.params);
            if (Files.mismatch(aPath, bPath) != -1) throw new AssertionError("Checkpoint continuation differs");
            try {
                HnaReinjectState.load(aPath, "wrong", restored.model.params);
                throw new AssertionError("Run signature was ignored");
            } catch (java.io.IOException expected) { }
        } finally {
            Files.deleteIfExists(aPath);
            Files.deleteIfExists(bPath);
        }
        System.out.println("HNA REINJECT E0: oracle isolation, lexical validation, order pairs, R5 gradients and exact resume passed");
    }
}
