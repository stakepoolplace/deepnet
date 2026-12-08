package fr.rcrn.arc;

import java.util.*;

/** No-regret metacontroller (ARC-AGI-3 v5, principle P3): EXP3, the bandit version of Hedge / multiplicative weights
 * (Freund & Schapire 1999; Auer et al. 2002). Exploration against an unknown environment is treated as a repeated game against
 * nature: every WINDOW actions one strategy (arm) is drawn from the mixed strategy p, and only its reward in [0, 1] is observed.
 * Rewards are the surprise rate of the window (fraction of actions whose effect the world models had not predicted). */
public final class Hedge {
    public static final double GAMMA = 0.2; public static final int WINDOW = 24;
    final int k; final double[] w; final Random rnd; int arm = 0, t = 0; double reward = 0; public final int[] pulls;
    /** learn = false (v6): no reward is trusted; the minimax mixed strategy against an unknown nature is uniform over the arms. */
    final boolean learn;
    public Hedge(int arms, long seed) { this(arms, seed, true); }
    public Hedge(int arms, long seed, boolean learn) { k = arms; w = new double[arms]; Arrays.fill(w, 1); rnd = new Random(seed); pulls = new int[arms]; this.learn = learn; draw(); }
    double p(int i) { double s = 0; for (double x : w) s += x; return (1 - GAMMA) * w[i] / s + GAMMA / k; }
    void draw() { double u = rnd.nextDouble(); arm = k - 1; for (int i = 0; i < k; i++) { u -= p(i); if (u <= 0) { arm = i; break; } } pulls[arm]++; }
    public int arm() { return arm; }
    /** One action executed under the current arm; surprise = its effect was not predicted. */
    public void step(boolean surprise) {
        reward += surprise ? 1 : 0; if (++t < WINDOW) return;
        double r = reward / t, est = r / p(arm); if (learn) w[arm] *= Math.exp(GAMMA * est / k);
        double max = 0; for (double x : w) max = Math.max(max, x); for (int i = 0; i < k; i++) w[i] /= max; // rescale (numerical)
        t = 0; reward = 0; draw();
    }
    public void reset() { Arrays.fill(w, 1); t = 0; reward = 0; draw(); }
    public String describe() { StringBuilder b = new StringBuilder(); for (int i = 0; i < k; i++) b.append(String.format(Locale.ROOT, "%d:p=%.2f,n=%d ", i, p(i), pulls[i])); return b.toString().trim(); }
}
