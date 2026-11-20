package fr.rcrn.neural;

import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.RecursiveReasoner;
import fr.rcrn.world.TemporalScenario;

import java.util.*;
import java.util.function.Consumer;
import java.util.function.ToDoubleFunction;

/** Boucle d'entraînement générique : mini-lots à gradients accumulés, clipping global, Adam, sélection sur validation. */
public final class ModelTrainer {
    private ModelTrainer() { }

    /** Un exemple d'entraînement : retourne la perte (scalaire) calculée sur le ruban courant. */
    public interface Sample { Mat loss(); }

    public static final class History {
        public final List<Double> epochLoss = new ArrayList<>();
        public final List<Double> validation = new ArrayList<>();
        public double bestValidation = Double.NEGATIVE_INFINITY;
        public int bestEpoch = -1;
        public long millis;
        public double maxGradNorm;
        public boolean allFinite = true;
    }

    /**
     * Entraîne `ps` sur `samples` pendant `epochs` epochs. À chaque epoch (ou tous les evalEvery), `validate` retourne
     * un score (plus grand = mieux) ; les meilleurs paramètres sont restaurés à la fin (sélection sur VALIDATION, jamais
     * sur le jeu de test).
     */
    public static History train(ParamStore ps, List<? extends Sample> samples, int epochs, int batchSize, double lr, double clipNorm,
                                long seed, ToDoubleFunction<ParamStore> validate, int evalEvery, Consumer<String> log) {
        History h = new History();
        long t0 = System.currentTimeMillis();
        Random rnd = new Random(seed);
        List<Sample> order = new ArrayList<>(samples);
        List<double[]> best = null;
        int totalSteps = epochs * ((order.size() + batchSize - 1) / batchSize);
        int stepNo = 0;
        for (int ep = 1; ep <= epochs; ep++) {
            Collections.shuffle(order, rnd);
            double sum = 0;
            int n = 0;
            for (int i = 0; i < order.size(); i += batchSize) {
                int end = Math.min(order.size(), i + batchSize);
                ps.zeroGrad();
                double batchLoss = 0;
                for (int k = i; k < end; k++) {
                    Tape.reset();
                    Mat loss = order.get(k).loss();
                    batchLoss += loss.scalar();
                    Tape.backward(loss);
                }
                ps.scaleGrad(1.0 / (end - i));
                double gn = ps.clipGlobalNorm(clipNorm);
                h.maxGradNorm = Math.max(h.maxGradNorm, gn);
                if (!ps.allFinite()) { h.allFinite = false; ps.zeroGrad(); continue; }
                // décroissance cosinus du pas d'apprentissage
                double frac = (double) stepNo / Math.max(1, totalSteps);
                double cur = lr * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * frac)));
                ps.adamStep(cur);
                stepNo++;
                sum += batchLoss;
                n += end - i;
            }
            h.epochLoss.add(sum / Math.max(1, n));
            if (validate != null && (ep % evalEvery == 0 || ep == epochs)) {
                double v = validate.applyAsDouble(ps);
                h.validation.add(v);
                if (v > h.bestValidation) { h.bestValidation = v; h.bestEpoch = ep; best = ps.snapshot(); }
                if (log != null) log.accept(String.format("epoch %d/%d perte=%.4f validation=%.3f", ep, epochs, sum / Math.max(1, n), v));
            } else if (log != null && ep % evalEvery == 0) {
                log.accept(String.format("epoch %d/%d perte=%.4f", ep, epochs, sum / Math.max(1, n)));
            }
        }
        if (best != null) ps.restore(best);
        h.millis = System.currentTimeMillis() - t0;
        return h;
    }

    /** Échantillons du raisonneur temporel (teacher forcing, pertes détaillées dans RecursiveReasoner). */
    public static List<Sample> temporalSamples(RcrnModel model, List<TemporalScenario> scenarios) {
        RecursiveReasoner rr = new RecursiveReasoner(model);
        List<Sample> out = new ArrayList<>();
        for (TemporalScenario s : scenarios) out.add(() -> rr.run(s, true).loss);
        return out;
    }
}
