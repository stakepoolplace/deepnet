package fr.rcrn.evaluation;

import fr.rcrn.neural.RcrnModel;
import fr.rcrn.neural.ad.Tape;
import fr.rcrn.reasoning.RecursiveReasoner;
import fr.rcrn.reasoning.Thought;
import fr.rcrn.world.TemporalOracle;
import fr.rcrn.world.TemporalScenario;

import java.util.List;

/** Métriques mesurées (jamais inventées) : exactitude, intervalles de Wilson, réutilisation récursive, coûts. */
public final class EvaluationMetrics {
    private EvaluationMetrics() { }

    public static double[] wilson(int k, int n) {
        if (n == 0) return new double[] { 0, 0 };
        double z = 1.96, ph = (double) k / n, dd = 1 + z * z / n, c = ph + z * z / (2 * n);
        double a = z * Math.sqrt(ph * (1 - ph) / n + z * z / (4.0 * n * n));
        return new double[] { Math.max(0, (c - a) / dd), Math.min(1, (c + a) / dd) };
    }

    public static final class Temporal {
        public int n, correct, deepN, reuseAndCorrect, reuseAny, deepCorrect;
        public double avgSteps, avgNodes, inferenceMillis;
        public boolean[] correctFlags;

        public double accuracy() { return n == 0 ? 0 : (double) correct / n; }
        /** Réutilisation récursive : sur les scénarios de profondeur >= 2, la réponse est juste ET un concept dérivé a été réutilisé. */
        public double recursiveReuseAccuracy() { return deepN == 0 ? 0 : (double) reuseAndCorrect / deepN; }
        public double reuseRate() { return deepN == 0 ? 0 : (double) reuseAny / deepN; }
        public double[] ci() { return wilson(correct, n); }

        @Override
        public String toString() {
            double[] ci = ci();
            return String.format("n=%d exactitude=%.1f%% (IC95 %.1f–%.1f) réutilisation=%.1f%% étapes=%.2f nœuds=%.1f",
                    n, 100 * accuracy(), 100 * ci[0], 100 * ci[1], 100 * recursiveReuseAccuracy(), avgSteps, avgNodes);
        }
    }

    public static Temporal temporal(RcrnModel model, List<TemporalScenario> scenarios) {
        RecursiveReasoner rr = new RecursiveReasoner(model);
        Temporal t = new Temporal();
        t.n = scenarios.size();
        t.correctFlags = new boolean[t.n];
        long t0 = System.nanoTime();
        double steps = 0, nodes = 0;
        for (int i = 0; i < t.n; i++) {
            TemporalScenario s = scenarios.get(i);
            Tape.reset();
            RecursiveReasoner.Result r = rr.run(s, false);
            boolean ok = r.answer == TemporalOracle.solve(s);
            t.correctFlags[i] = ok;
            if (ok) t.correct++;
            if (s.depth >= 2) {
                t.deepN++;
                if (ok) t.deepCorrect++;
                if (r.reusedDerived) t.reuseAny++;
                if (ok && r.reusedDerived) t.reuseAndCorrect++;
            }
            steps += r.thoughts.size();
            nodes += r.graph.nodeCount();
        }
        t.avgSteps = steps / t.n;
        t.avgNodes = nodes / t.n;
        t.inferenceMillis = (System.nanoTime() - t0) / 1e6 / t.n;
        Tape.reset();
        return t;
    }
}
