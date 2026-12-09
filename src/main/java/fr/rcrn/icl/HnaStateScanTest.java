package fr.rcrn.icl;

import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Param;
import fr.rcrn.neural.ad.Tape;

import java.util.Arrays;
import java.util.Random;

/** Standalone numerical and functional checks. */
public final class HnaStateScanTest {
    public static void main(String[] args) {
        softDerivative();
        latentMatchesD6();
        noOracleInput();
        System.out.println("HNA D7: analytic and finite-difference gradients, D6 parity, and input isolation passed");
    }

    private static void softDerivative() {
        Tape.reset();
        Mat logits = new Param("logits", 1, 12);
        Mat code = new Param("codes", 6, 1);
        for (int i = 0; i < code.r; i++) code.v[i] = i;
        logits.v[6] = 100;
        Mat state = HnaStateScan.softState(logits, code);
        close(state.v[0], 2.5, 1e-14);
        Tape.backward(state);
        for (int i = 0; i < code.r; i++) {
            close(logits.g[i], (i - 2.5) / 6, 1e-14);
            close(code.g[i], 1.0 / 6, 1e-14);
        }
        for (int i = code.r; i < logits.c; i++) close(logits.g[i], 0, 0);
        double h = 1e-5;
        Tape.reset();
        logits.v[4] = h;
        double right = HnaStateScan.softState(logits, code).v[0];
        Tape.reset();
        logits.v[4] = -h;
        double left = HnaStateScan.softState(logits, code).v[0];
        close((right - left) / (2 * h), 0.25, 1e-9);
    }

    private static void latentMatchesD6() {
        var model = HnaScanPilot.model();
        var e = HnaUnitPilot.sample(new HcmtWorld(0), new Random(11), HcmtWorld.Split.VAL);
        Tape.reset();
        Mat reference = HnaScanPilot.forward(model, e, true);
        Tape.backward(Ops.crossEntropy(reference, e.answer));
        double[] expectedGradient = model.tokens.E.g.clone();
        model.params.zeroGrad();
        Tape.reset();
        var input = HnaStateScan.input(e, HnaStateScan.Words.ID);
        Mat actual = HnaStateScan.forward(model, input, HnaStateScan.Interface.LATENT).getLast();
        if (!Arrays.equals(reference.v, actual.v)) throw new AssertionError("D6 forward parity");
        Tape.backward(Ops.crossEntropy(actual, e.answer));
        for (int j = 0; j < expectedGradient.length; j++)
            close(expectedGradient[j], model.tokens.E.g[j], 1e-13);
    }

    private static void noOracleInput() {
        var model = HnaScanPilot.model();
        var world = new HcmtWorld(0);
        var e = HnaUnitPilot.sample(world, new Random(3), HcmtWorld.Split.TEST_STRUCT);
        // Keep only fields declared as inputs. Even word IDs are absent in the letters arm.
        var observation = new HcmtWorld.Episode();
        observation.tokens = e.tokens.clone();
        observation.unitEnds = e.unitEnds.clone();
        for (var bridge : HnaStateScan.Interface.values()) {
            Tape.reset();
            var predicted = HnaStateScan.forward(model, HnaStateScan.input(observation, HnaStateScan.Words.LETTERS), bridge);
            if (predicted.size() != e.fseq.length) throw new AssertionError("One prediction per word");
            Tape.reset();
            var full = HnaStateScan.forward(model, HnaStateScan.input(e, HnaStateScan.Words.LETTERS), bridge);
            for (int i = 0; i < full.size(); i++)
                if (!Arrays.equals(predicted.get(i).v, full.get(i).v)) throw new AssertionError("Label leakage");
        }
        var input = HnaStateScan.input(observation, HnaStateScan.Words.LETTERS);
        Tape.reset();
        var predictions = HnaStateScan.forward(model, input, HnaStateScan.Interface.HARD_STATE);
        int state = input.initialToken() - HcmtWorld.TOK_STATE;
        for (int j = 0; j < predictions.size(); j++) {
            Tape.reset();
            Mat independent = HnaStateScan.single(model, state, input.words().get(j));
            if (!Arrays.equals(predictions.get(j).v, independent.v)) throw new AssertionError("Hard rollout identity");
            state = HnaStateScan.argmax(independent, HcmtWorld.NS);
        }
    }

    private static void close(double observed, double expected, double tolerance) {
        if (!Double.isFinite(observed) || Math.abs(observed - expected) > tolerance)
            throw new AssertionError(observed + " versus " + expected);
    }
}
