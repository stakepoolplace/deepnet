package fr.rcrn.cogloop.memory.bench;

import fr.rcrn.cogloop.memory.*;

import java.io.*;
import java.util.*;
import java.util.concurrent.*;

/** Point d'entree des experiences : data | calibrate | select | test. Resultats dans experiments/cogloop/memory/results/. */
public final class MemMain {
    static final int THREADS = 3;
    static String out = "experiments/cogloop/memory/results";

    public static void main(String[] a) throws Exception {
        String cmd = a.length > 0 ? a[0] : "data";
        switch (cmd) {
            case "data" -> data();
            case "calibrate" -> new Experiments().calibrate(a);
            case "select" -> new Experiments().select(a);
            case "test" -> new Experiments().test(a);
            case "analyze" -> Experiments.analyzeOnly();
            default -> throw new IllegalArgumentException(cmd);
        }
    }

    static Data load(boolean setB) throws Exception {
        long t0 = System.currentTimeMillis();
        Data d = Data.build(Integer.getInteger("poolA", 400), Integer.getInteger("poolB", 250), Integer.getInteger("probeInst", 70), Integer.getInteger("perInst", 4), setB, THREADS);
        System.err.println("data built in " + (System.currentTimeMillis() - t0) / 1000 + " s");
        return d;
    }

    static void data() throws Exception {
        boolean setB = Boolean.getBoolean("setB");
        Data d = load(setB);
        for (Map.Entry<String, List<Decision>> e : d.poolA.bySource().entrySet()) {
            List<Decision> l = e.getValue(); int err = 0; for (Decision x : l) if (x.regret() > 0) err++;
            System.out.printf("poolA %s n=%d regret>0 %.3f%n", e.getKey(), l.size(), err / (double) l.size());
        }
        System.out.println("poolB total " + d.poolB.total());
        for (var e : Map.of("valA", d.valA, "valB", d.valB, "testId", d.testId, "testSize", d.testSize, "testForm", d.testForm).entrySet())
            System.out.printf("%s states=%d chance=%.3f%n", e.getKey(), e.getValue().size(), e.getValue().chance());
    }
}
