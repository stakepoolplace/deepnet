package fr.rcrn.icl;

import fr.rcrn.neural.ad.Ops;
import fr.rcrn.neural.ad.Param;
import fr.rcrn.neural.ad.Tape;

import java.util.Arrays;
import java.util.List;
import java.util.Random;

public final class HnaTest {
    private static int checks;
    private static void check(boolean ok, String label) {
        if (!ok) throw new AssertionError(label);
        System.out.println("PASS " + label);
        checks++;
    }

    private static double[] forward(Hna model, int[] tokens, Hna.Intervention patch) {
        Tape.reset();
        return model.forward(tokens, patch).logits().v.clone();
    }

    public static void main(String[] args) {
        var config = new Hna.Config(3, 2, 8, 12, false, Hna.Exchange.LEARNED);
        var learned = new Hna(config, 71);
        var fixed = new Hna(new Hna.Config(3, 2, 8, 12, false, Hna.Exchange.FIXED), 71);
        var tied = new Hna(new Hna.Config(3, 2, 8, 12, true, Hna.Exchange.FIXED), 71);
        var independent = new Hna(new Hna.Config(3, 2, 8, 12, false, Hna.Exchange.NONE), 71);
        int[] tokens = {22, 16, 2, 4, 23};
        int[] future = {22, 16, 2, 5, 23};
        for (Hna model : List.of(learned, fixed, tied, independent)) {
            var a = forward(model, tokens, null);
            var b = forward(model, future, null);
            check(Arrays.equals(Arrays.copyOf(a, 36), Arrays.copyOf(b, 36)),
                    "causal prefix " + model.config);
            check(!Arrays.equals(a, b), "suffix sensitivity " + model.config);
            Tape.reset();
            var out = model.forward(tokens, null);
            var row = out.productions().get(0).get(0).copyOfRow(1);
            check(Arrays.equals(a, forward(model, tokens, new Hna.Intervention(0, 0, 1, row))),
                    "exact self transplant " + model.config);
            check(!Arrays.equals(a, forward(model, tokens, new Hna.Intervention(0, 0, -1, null))),
                    "group neutralization " + model.config);
            Tape.reset();
            var normal = model.forward(tokens, null).groups()[1].v.clone();
            Tape.reset();
            var lesion = model.forward(tokens, new Hna.Intervention(0, 0, 1, null)).groups()[1].v;
            check(Arrays.equals(normal, lesion) == (model.config.exchange() == Hna.Exchange.NONE),
                    "cross-group dependency " + model.config);
        }
        check(tied.params.count() < fixed.params.count(), "physical sharing saves parameters");
        check(tied.params.all().stream().noneMatch(p -> p.name.startsWith("g1.")), "shared block registered once");

        HcmtWorld world = new HcmtWorld(0);
        var example = world.gen(new Random(5), HcmtWorld.Split.TRAIN, HcmtWorld.COMP);
        learned.params.zeroGrad();
        Tape.reset();
        Tape.backward(learned.loss(example));
        for (String prefix : List.of("g0.gate", "g1.ff", "g2.att", "tokens")) {
            Param p = learned.params.all().stream().filter(x -> x.name.startsWith(prefix)).findFirst().orElseThrow();
            int coordinate = 0;
            for (int i = 1; i < p.g.length; i++) if (Math.abs(p.g[i]) > Math.abs(p.g[coordinate])) coordinate = i;
            double original = p.v[coordinate], analytical = p.g[coordinate], h = 1e-5;
            p.v[coordinate] = original + h;
            Tape.reset();
            double high = learned.loss(example).scalar();
            p.v[coordinate] = original - h;
            Tape.reset();
            double low = learned.loss(example).scalar();
            p.v[coordinate] = original;
            check(Math.abs(analytical) > 1e-8 && Math.abs(analytical - (high - low) / (2 * h)) < 1e-6,
                    "finite difference " + prefix);
        }

        List<HcmtWorld.Episode> lot = List.of(example);
        learned.step(lot, 0.001);
        var state = HcmtCheckpoint.deepCopy(new HcmtCheckpoint.Store(learned.params));
        Random sampler = new Random(51);
        Random savedSampler = HcmtCheckpoint.deepCopy(sampler);
        var next = world.gen(sampler, HcmtWorld.Split.TRAIN, HcmtWorld.COMP);
        learned.step(List.of(next), 0.001);
        Hna restored = new Hna(config, 999);
        state.restore(restored.params);
        restored.step(List.of(world.gen(savedSampler, HcmtWorld.Split.TRAIN, HcmtWorld.COMP)), 0.001);
        check(Arrays.equals(HcmtCheckpoint.bytes(new HcmtCheckpoint.Store(learned.params)),
                HcmtCheckpoint.bytes(new HcmtCheckpoint.Store(restored.params))),
                "serialized Adam state and sampler resume bitwise");
        check(learned.params.allFinite(), "finite parameters and gradients");
        System.out.println("HNA T0 " + checks + " checks passed");
    }
}
