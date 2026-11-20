package fr.rcrn.neural;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.io.IOException;

/** Configuration du MVP (lisible depuis config/mvp.json). */
public class RcrnConfig {
    public int d = 32;
    public int heads = 4;
    public int hidden = 64;
    /** Variante D = false/false : attention sans biais de relations ni de contexte/objectif. */
    public boolean useRelations = true;
    public boolean useContext = true;
    /** true = état récurrent (vecteur) ; false = la mémoire du raisonnement est le GRAPHE (nœuds consommés/dérivés). */
    public boolean useRecurrentState = false;
    public int maxSteps = 10;
    public int evaluatorCandidates = 2;
    public boolean useEvaluator = true;
    public long seed = 1;
    public double lr = 3e-3;
    public int batchSize = 16;
    public double clipNorm = 5.0;

    public RcrnConfig copy() {
        RcrnConfig c = new RcrnConfig();
        c.d = d; c.heads = heads; c.hidden = hidden; c.useRelations = useRelations; c.useContext = useContext;
        c.useRecurrentState = useRecurrentState; c.maxSteps = maxSteps; c.evaluatorCandidates = evaluatorCandidates; c.useEvaluator = useEvaluator;
        c.seed = seed; c.lr = lr; c.batchSize = batchSize; c.clipNorm = clipNorm;
        return c;
    }

    public static RcrnConfig load(File f) throws IOException {
        return new ObjectMapper().readValue(f, RcrnConfig.class);
    }
}
