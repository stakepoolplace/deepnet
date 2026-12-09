package fr.rcrn.icl;

import java.util.Arrays;

public final class HnaFactorTest {
    public static void main(String[] args) {
        for (long seed : new long[]{34101, 34102}) {
            var w = new HnaFactorPilot.World(seed);
            boolean noncommuting = false;
            for (int action = 0; action < 8; action++) {
                boolean[] seen = new boolean[8];
                for (int x = 0; x < 8; x++) {
                    int y = w.apply(x, action);
                    if (seen[y]) throw new AssertionError("Action should be a permutation");
                    seen[y] = true;
                    for (int b = 0; b < 8; b++)
                        noncommuting |= w.apply(y, b) != w.apply(w.apply(x, b), action);
                }
            }
            if (!noncommuting) throw new AssertionError("Need noncommuting effects");
        }
        var model = new HnaFactorPilot(1);
        for (var bridge : HnaFactorPilot.Bridge.values())
            if (!Arrays.equals(model.predict(3, new int[]{1}, bridge),
                    Arrays.copyOf(model.predict(3, new int[]{1, 7}, bridge), 1)))
                throw new AssertionError("A future action changed the first prediction");
        System.out.println("HNA E1: factor permutation, noncommutativity and causal prediction passed");
    }
}
