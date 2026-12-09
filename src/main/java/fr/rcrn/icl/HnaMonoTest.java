package fr.rcrn.icl;

import java.util.Random;

public final class HnaMonoTest {
    public static void main(String[] args) {
        var world = new HcmtWorld(35101);
        Random random = new Random(3919);
        for (int i = 0; i < 500; i++) {
            var pair = HnaMonoPilot.assocPair(world, random);
            var original = pair.original();
            var changed = pair.changed();
            int differences = 0;
            for (int j = 0; j < original.observations().length; j++) {
                if (original.observations()[j] != changed.observations()[j]) {
                    differences++;
                    if (world.wordF[changed.observations()[j]] != changed.target())
                        throw new AssertionError("Wrong reassigned value");
                }
            }
            if (differences != 1 || original.target() == changed.target())
                throw new AssertionError("Expected one discriminating ASSOCIATIVE change");
            var ctx = world.contextPair(random, HcmtWorld.Split.VAL);
            var a = HnaMonoPilot.observe(ctx[0]);
            var b = HnaMonoPilot.observe(ctx[1]);
            if (a.target() == b.target() || !java.util.Arrays.equals(
                    java.util.Arrays.copyOfRange(a.observations(), 2, a.observations().length),
                    java.util.Arrays.copyOfRange(b.observations(), 2, b.observations().length)))
                throw new AssertionError("Expected a context-only change");
        }
        System.out.println("HNA mono: 500 one-field ASSOC and CTX pairs checked");
    }
}
