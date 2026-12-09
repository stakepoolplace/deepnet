package fr.rcrn.icl;

import java.util.Arrays;
import java.util.Random;

public final class HnaFeedbackTest {
    public static void main(String[] args) {
        var world = new HcmtWorld(0);
        var random = new Random(56101);
        for (int i = 0; i < 96; i++) {
            var e = HnaUnitPilot.sample(world, random, HcmtWorld.Split.TRAIN);
            int next = world.apply(e.fseq[0], e.x0);
            if (!Arrays.equals(HnaFeedbackPilot.consequences(e), new int[]{next, e.answer}))
                throw new AssertionError("Consequences must align with completed words");
        }
        System.out.println("HNA D4: 96 consequence alignments verified");
    }
}
