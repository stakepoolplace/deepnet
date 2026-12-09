package fr.rcrn.icl;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/** E3 instrument. Training and extrapolation have disjoint radii, invariant under every action. */
final class HnaContinuousWorld {
    enum Band { SEEN_RADIUS, HELD_RADIUS }
    enum Regime { SIGNED_PERMUTATIONS, ROTATIONS }
    record Observation(double[] initial, int[] actions) {}
    record Episode(Observation observations, List<double[]> truth) {}
    static final int WIDTH = 3, ACTIONS = 6;
    private final double[][][] matrices = new double[ACTIONS][WIDTH][WIDTH];

    HnaContinuousWorld(long seed, Regime regime) {
        Random random = new Random(seed);
        var labels = new ArrayList<Integer>();
        for (int j = 0; j < ACTIONS; j++) labels.add(j);
        Collections.shuffle(labels, random);
        for (int j = 0; j < ACTIONS; j++) {
            int axis = j / 2, i = (axis + 1) % WIDTH, k = (axis + 2) % WIDTH;
            double magnitude = regime == Regime.SIGNED_PERMUTATIONS ? Math.PI / 2 : Math.PI / (3 + axis);
            double angle = (j % 2 == 0 ? 1 : -1) * magnitude;
            double c = regime == Regime.SIGNED_PERMUTATIONS ? 0 : Math.cos(angle);
            double s = regime == Regime.SIGNED_PERMUTATIONS ? Math.signum(angle) : Math.sin(angle);
            var matrix = matrices[labels.get(j)];
            matrix[axis][axis] = 1;
            matrix[i][i] = matrix[k][k] = c;
            matrix[k][i] = s;
            matrix[i][k] = -s;
        }
    }

    double[] step(double[] state, int action) {
        if (state.length != WIDTH || action < 0 || action >= ACTIONS) throw new IllegalArgumentException("Invalid argument");
        double[] next = new double[WIDTH];
        for (int i = 0; i < WIDTH; i++) for (int j = 0; j < WIDTH; j++)
            next[i] += matrices[action][i][j] * state[j];
        return next;
    }

    Episode sample(Random random, Band band, int length) {
        if (length < 1 || length > 100) throw new IllegalArgumentException("Unsupported length");
        double[] state = random.doubles(WIDTH).map(u -> 2 * u - 1).toArray();
        double norm = Math.sqrt(squared(state));
        while (norm == 0 || norm > 1) {
            state = random.doubles(WIDTH).map(u -> 2 * u - 1).toArray();
            norm = Math.sqrt(squared(state));
        }
        double radius = band == Band.SEEN_RADIUS ? random.nextDouble(.15, .70) : random.nextDouble(.85, 1.0);
        for (int j = 0; j < WIDTH; j++) state[j] *= radius / norm;
        int[] actions = random.ints(length, 0, ACTIONS).toArray();
        var observations = new Observation(state, actions);
        var truth = new ArrayList<double[]>();
        for (int action : actions) {
            state = step(state, action);
            truth.add(state);
        }
        return new Episode(observations, List.copyOf(truth));
    }

    static double squared(double[] vector) {
        double n = 0;
        for (double value : vector) n += value * value;
        return n;
    }

    public static void main(String[] args) {
        int n = 0;
        for (Regime regime : Regime.values()) for (int seed : new int[]{37101, 37102}) {
            var world = new HnaContinuousWorld(seed, regime);
            boolean noncommuting = false;
            for (int a = 0; a < ACTIONS; a++) for (int b = 0; b < ACTIONS; b++) {
                double[] p = {.3, -.2, .4};
                double[] x = world.step(world.step(p, a), b), y = world.step(world.step(p, b), a);
                for (int j = 0; j < WIDTH; j++) noncommuting |= Math.abs(x[j] - y[j]) > 1e-8;
            }
            if (!noncommuting) throw new AssertionError("Order is not discriminating");
            Random random = new Random(seed);
            for (Band band : Band.values()) for (int i = 0; i < 128; i++) {
                var e = world.sample(random, band, 100);
                double radius = Math.sqrt(squared(e.observations.initial));
                if (band == Band.SEEN_RADIUS ? radius > .70 : radius < .85)
                    throw new AssertionError("Radius partition violated");
                for (double[] state : e.truth) {
                    if (Math.abs(Math.sqrt(squared(state)) - radius) > 1e-12)
                        throw new AssertionError("A transition changed radius");
                    n++;
                }
            }
        }
        System.out.printf("E3 instrument: %d oracle steps, disjoint radii and noncommutativity checked%n", n);
    }
}
