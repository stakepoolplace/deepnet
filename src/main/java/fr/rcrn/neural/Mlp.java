package fr.rcrn.neural;

import fr.rcrn.neural.ad.*;
import java.util.Random;

/** Perceptron à une couche cachée (tanh) avec LayerNorm optionnel en sortie de couche cachée. */
public final class Mlp {
    private final Linear l1, l2;

    public Mlp(ParamStore ps, String name, int in, int hidden, int out, Random rnd) {
        l1 = new Linear(ps, name + ".l1", in, hidden, rnd);
        l2 = new Linear(ps, name + ".l2", hidden, out, rnd);
    }

    public Mat forward(Mat x) { return l2.forward(Ops.tanh(l1.forward(x))); }
}
