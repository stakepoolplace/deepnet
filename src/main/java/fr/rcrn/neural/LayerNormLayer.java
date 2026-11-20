package fr.rcrn.neural;

import fr.rcrn.neural.ad.*;

public final class LayerNormLayer {
    private final Param gamma, beta;

    public LayerNormLayer(ParamStore ps, String name, int d) {
        gamma = ps.add(Param.constant(name + ".gamma", 1, d, 1.0));
        beta = ps.add(Param.constant(name + ".beta", 1, d, 0.0));
    }

    public Mat forward(Mat x) { return Ops.layerNorm(x, gamma, beta); }
}
