package fr.rcrn.neural;

import fr.rcrn.neural.ad.*;
import java.util.Random;

/** Table d'embeddings apprise. */
public final class Embedding {
    public final Param E;

    public Embedding(ParamStore ps, String name, int vocab, int d, Random rnd) {
        E = ps.add(Param.normal(name + ".E", vocab, d, 0.3, rnd));
    }

    public Mat lookup(int... idx) { return Ops.gatherRows(E, idx); }
    public int vocab() { return E.r; }
}
