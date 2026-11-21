package fr.rcrn.cogloop.memory.bench;

import java.util.Random;
import java.util.function.ToDoubleFunction;

/** Strategie d'evolution (mu/mu, lambda) deterministe : moyenne des mu meilleurs enfants ; sigma decroissant. Apprend les parametres de la saillance. */
public final class Es {
    private Es() {}
    public record Result(double[] mean, double finalFitness, double initFitness) {}

    public static Result train(double[] init, int pop, int mu, int gens, double sigma0, double decay, ToDoubleFunction<double[]> fitness, long seed) {
        Random rng = new Random(seed);
        double[] m = init.clone();
        double f0 = fitness.applyAsDouble(m), sigma = sigma0;
        double[] best = m.clone(); double bestF = f0;
        for (int g = 0; g < gens; g++) {
            double[][] ch = new double[pop][]; double[] fit = new double[pop];
            for (int i = 0; i < pop; i++) {
                ch[i] = m.clone();
                for (int j = 0; j < m.length; j++) ch[i][j] += sigma * rng.nextGaussian();
                fit[i] = fitness.applyAsDouble(ch[i]);
            }
            Integer[] ord = new Integer[pop];
            for (int i = 0; i < pop; i++) ord[i] = i;
            java.util.Arrays.sort(ord, (a, b) -> Double.compare(fit[b], fit[a]));
            double[] nm = new double[m.length];
            for (int k = 0; k < mu; k++) for (int j = 0; j < m.length; j++) nm[j] += ch[ord[k]][j] / mu;
            m = nm;
            if (fit[ord[0]] > bestF) { bestF = fit[ord[0]]; best = ch[ord[0]].clone(); }
            sigma *= decay;
        }
        return new Result(m, fitness.applyAsDouble(m), f0);
    }
}
