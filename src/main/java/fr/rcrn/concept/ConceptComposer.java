package fr.rcrn.concept;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Moteur de composition (ConceptCompositionEngine) : combine jusqu'à SLOTS représentations de concepts (chacune
 * associée à un rôle) en UNE représentation de proposition, calculée par un réseau (pas un identifiant).
 * Des décodeurs de slots (têtes auxiliaires) permettent de mesurer si la structure est bien encodée.
 */
public final class ConceptComposer {
    public static final int SLOTS = 4;
    private final ConceptEncoder enc;
    private final Param roles;                 // [SLOTS × d]
    private final Mlp mlp;
    private final LayerNormLayer ln;
    private final Linear[] slotDecoder;
    public final int d;

    /** Proposition candidate : embedding calculé + structure interprétable (ids des composants). */
    public static final class Composed {
        public final Mat embedding;
        public final List<String> componentIds;
        public final List<Mat> componentEmbeddings;

        Composed(Mat embedding, List<String> componentIds, List<Mat> componentEmbeddings) {
            this.embedding = embedding;
            this.componentIds = componentIds;
            this.componentEmbeddings = componentEmbeddings;
        }
    }

    public ConceptComposer(ParamStore ps, ConceptEncoder enc, int hidden, Random rnd) {
        this.enc = enc;
        this.d = enc.d;
        roles = ps.add(Param.normal("comp.roles", SLOTS, d, 0.3, rnd));
        mlp = new Mlp(ps, "comp.mlp", SLOTS * d, hidden, d, rnd);
        ln = new LayerNormLayer(ps, "comp.ln", d);
        slotDecoder = new Linear[SLOTS];
        for (int s = 0; s < SLOTS; s++) slotDecoder[s] = new Linear(ps, "comp.dec" + s, d, enc.vocabSize(), rnd);
    }

    /** Compose des concepts élémentaires désignés par leur nom (composants = noms). */
    public Composed composeNames(List<String> names) {
        List<Mat> embs = new ArrayList<>();
        for (String n : names) embs.add(enc.embed(n));
        return compose(names, embs);
    }

    /** Compose des embeddings déjà calculés (éventuellement dérivés) ; ids = identifiants des composants. */
    public Composed compose(List<String> ids, List<Mat> embs) {
        if (embs.size() > SLOTS || embs.isEmpty()) throw new IllegalArgumentException("1 à " + SLOTS + " composants attendus");
        List<Mat> slots = new ArrayList<>();
        for (int s = 0; s < SLOTS; s++) {
            Mat x = s < embs.size() ? embs.get(s) : enc.embed(ConceptEncoder.EMPTY);
            slots.add(Ops.add(x, Ops.sliceRows(roles, s, s + 1)));
        }
        Mat h = ln.forward(mlp.forward(Ops.concatCols(slots)));
        return new Composed(h, new ArrayList<>(ids), new ArrayList<>(embs));
    }

    /** Logits [1 × vocab] de l'identité du composant du slot s, décodés depuis la proposition. */
    public Mat slotLogits(Mat embedding, int slot) { return slotDecoder[slot].forward(embedding); }

    /** Décode l'identité la plus probable de chaque slot (diagnostic de composition). */
    public int[] decodeSlots(Mat embedding) {
        int[] out = new int[SLOTS];
        for (int s = 0; s < SLOTS; s++) {
            Mat l = slotLogits(embedding, s);
            int best = 0;
            for (int j = 1; j < l.c; j++) if (l.v[j] > l.v[best]) best = j;
            out[s] = best;
        }
        return out;
    }
}
