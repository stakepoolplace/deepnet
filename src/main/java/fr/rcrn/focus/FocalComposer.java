package fr.rcrn.focus;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Émergence d'une focale : plusieurs concepts activés conjointement (poids d'attention) sont COMPOSÉS en un nouveau concept plus abstrait,
 * réifié comme nœud du graphe (arêtes hiérarchiques constituant -> nouveau) qui peut ensuite servir de point de focalisation.
 * Aucune liste fermée : le nombre et le contenu des focales ne sont limités que par le graphe.
 */
public final class FocalComposer {
    public record Created(int node, Mat gate, int[] constituents, Mat embedding) { }

    public final int d;
    private final Mlp compose;
    private final Linear gate;

    public FocalComposer(ParamStore ps, String name, int d, int hidden, Random rnd) {
        this.d = d;
        compose = new Mlp(ps, name + ".compose", d, hidden, d, rnd);
        gate = new Linear(ps, name + ".gate", d + 1, 1, rnd);
    }

    /** Calcule l'embedding candidat et la porte d'acceptation à partir des poids d'attention [1 x n] sur les nœuds du graphe. */
    public record Candidate(Mat embedding, Mat gate, int[] constituents) { }

    public Candidate propose(FocusGraph g, Mat weights, int topK) {
        Mat pooled = Ops.matmul(weights, g.embeddings());
        Mat cand = Ops.tanh(compose.forward(pooled));
        // statistique du second ordre : dispersion des CONSTITUANTS RETENUS (les concepts réellement composés) autour de leur moyenne
        Integer[] order = new Integer[g.size()];
        for (int i = 0; i < order.length; i++) order[i] = i;
        Arrays.sort(order, (x, y) -> Double.compare(weights.v[y], weights.v[x]));
        int kk = Math.min(topK, order.length);
        Mat K = g.embeddings();
        double[] mean = new double[d];
        for (int r = 0; r < kk; r++) for (int j = 0; j < d; j++) mean[j] += K.v[order[r] * d + j] / kk;
        double disp = 0;
        for (int r = 0; r < kk; r++) for (int j = 0; j < d; j++) { double x = K.v[order[r] * d + j] - mean[j]; disp += x * x / kk; }
        double wsum = 1;
        Mat dm = new Mat(1, 1);
        dm.v[0] = disp / wsum;
        Mat gt = Ops.sigmoid(gate.forward(Ops.concatCols(List.of(pooled, dm))));
        Integer[] idx = new Integer[g.size()];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Double.compare(weights.v[b], weights.v[a]));
        int k = Math.min(topK, idx.length);
        int[] cs = new int[k];
        for (int i = 0; i < k; i++) cs[i] = idx[i];
        return new Candidate(cand, gt, cs);
    }

    /** Réifie le candidat comme nouvelle abstraction du graphe. */
    public Created commit(FocusGraph g, Candidate c, int hierType, String label) {
        int node = g.addAbstraction(c.embedding(), c.constituents(), hierType, label);
        return new Created(node, c.gate(), c.constituents(), c.embedding());
    }
}
