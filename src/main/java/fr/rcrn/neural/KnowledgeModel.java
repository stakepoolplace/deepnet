package fr.rcrn.neural;

import fr.rcrn.concept.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.*;

import java.util.*;

/**
 * Têtes de connaissance : (1) prédiction du TYPE DE RELATION entre deux concepts (6 types + aucune), (2) détection
 * NEURONALE de conflit entre deux propositions composées, (3) exactitude de composition (décodage des 4 slots).
 * La détection symbolique exacte est dans ConceptGraph (validateur) : les deux sont évaluées séparément.
 */
public final class KnowledgeModel {
    public final RcrnConfig cfg;
    public final ParamStore ps = new ParamStore();
    public final ConceptEncoder encoder;
    public final ConceptComposer composer;
    private final Mlp relHead, conflictHead;

    public KnowledgeModel(RcrnConfig cfg) {
        this.cfg = cfg;
        Random rnd = new Random(cfg.seed);
        encoder = new ConceptEncoder(ps, cfg.d, WorldVocabulary.entries(), rnd);
        composer = new ConceptComposer(ps, encoder, cfg.hidden, rnd);
        relHead = new Mlp(ps, "know.rel", 3 * cfg.d, cfg.hidden, Ontology.CLASSES.size() + 1, rnd);
        conflictHead = new Mlp(ps, "know.conflict", 4 * cfg.d, cfg.hidden, 1, rnd);
    }

    public Mat relationLogits(String head, String tail) {
        Mat h = encoder.embed(head), t = encoder.embed(tail);
        return relHead.forward(Ops.concatCols(List.of(h, t, Ops.mul(h, t))));
    }

    public int predictRelation(String head, String tail) {
        Mat l = relationLogits(head, tail);
        int b = 0;
        for (int j = 1; j < l.c; j++) if (l.v[j] > l.v[b]) b = j;
        return b;
    }

    /** Une proposition = [prédicat, arguments...] composé par le réseau. */
    public ConceptComposer.Composed proposition(List<String> names) { return composer.composeNames(names); }

    public Mat conflictLogit(ConceptComposer.Composed a, ConceptComposer.Composed b) {
        Mat x = a.embedding, y = b.embedding;
        Mat diff = Ops.sub(x, y);
        return conflictHead.forward(Ops.concatCols(List.of(x, y, Ops.mul(x, y), Ops.mul(diff, diff))));
    }

    public boolean predictConflict(List<String> a, List<String> b) {
        return conflictLogit(proposition(a), proposition(b)).v[0] > 0;
    }
}
