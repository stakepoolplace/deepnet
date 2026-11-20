package fr.rcrn.neural;

import fr.rcrn.neural.ad.*;
import java.util.Random;

/** Couche affine x·W + b. */
public final class Linear {
    public final Param W, b;

    public Linear(ParamStore ps, String name, int in, int out, Random rnd) {
        W = ps.add(Param.xavier(name + ".W", in, out, rnd));
        b = ps.add(Param.constant(name + ".b", 1, out, 0.0));
    }

    public Mat forward(Mat x) { return Ops.addRow(Ops.matmul(x, W), b); }
}
