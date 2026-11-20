package fr.rcrn.unit;

import fr.rcrn.neural.ad.*;

import java.util.List;
import java.util.Random;
import java.util.function.Supplier;

/** Vérification des gradients analytiques par différences finies centrées. */
public final class GradCheck {
    private GradCheck() { }

    /** Retourne l'erreur relative maximale (|fd - an| / max(1, |fd|, |an|)) sur les éléments testés. */
    public static double maxRelError(Supplier<Mat> loss, ParamStore ps, int samplesPerParam, long seed) {
        Tape.reset();
        ps.zeroGrad();
        Mat l = loss.get();
        Tape.backward(l);
        List<Param> params = ps.all();
        double[][] analytic = new double[params.size()][];
        for (int i = 0; i < params.size(); i++) analytic[i] = params.get(i).g.clone();
        Random r = new Random(seed);
        final double h = 1e-6;
        double worst = 0;
        for (int pi = 0; pi < params.size(); pi++) {
            Param p = params.get(pi);
            int n = p.v.length;
            int k = Math.min(samplesPerParam, n);
            for (int s = 0; s < k; s++) {
                int idx = n <= samplesPerParam ? s : r.nextInt(n);
                double orig = p.v[idx];
                p.v[idx] = orig + h;
                Tape.reset();
                double lp = loss.get().scalar();
                p.v[idx] = orig - h;
                Tape.reset();
                double lm = loss.get().scalar();
                p.v[idx] = orig;
                double fd = (lp - lm) / (2 * h);
                double an = analytic[pi][idx];
                double err = Math.abs(fd - an) / Math.max(1.0, Math.max(Math.abs(fd), Math.abs(an)));
                worst = Math.max(worst, err);
            }
        }
        Tape.reset();
        return worst;
    }
}
