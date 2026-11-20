package fr.rcrn.focus;

import fr.rcrn.neural.ad.Mat;

import java.util.*;

/**
 * Mémoire de focales : conserve l'embedding de focales réifiées dans des épisodes précédents (aucun poids n'est modifié).
 * Dans un nouvel épisode, elles sont réinsérées comme nœuds ordinaires du graphe, reliées par une relation latérale de SIMILARITÉ aux
 * nœuds dont l'embedding leur ressemble : le moteur de zoom les atteint comme n'importe quel autre concept.
 */
public final class FocalMemory {
    private final List<double[]> store = new ArrayList<>();
    public final int capacity, d;

    public FocalMemory(int capacity, int d) { this.capacity = capacity; this.d = d; }

    public void add(Mat embedding) {
        if (embedding == null || embedding.r != 1 || embedding.c != d) throw new IllegalArgumentException("embedding de focale invalide");
        for (double x : embedding.v) if (Double.isNaN(x) || Double.isInfinite(x)) throw new IllegalArgumentException("embedding non fini");
        if (store.size() >= capacity) store.remove(0);
        store.add(embedding.v.clone());
    }

    public int size() { return store.size(); }

    private static double cos(double[] a, double[] b) {
        double s = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) { s += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
        return s / (Math.sqrt(na * nb) + 1e-12);
    }

    /** Réinsère les focales mémorisées dans {@code g} ; retourne leurs indices de nœuds. */
    public List<Integer> attach(FocusGraph g, int similarityType, double threshold) {
        int n0 = g.size();
        List<Integer> out = new ArrayList<>();
        for (double[] e : store) {
            Mat m = Mat.row(e.clone());
            int node = g.addNode(m, "mémoire");
            out.add(node);
            for (int i = 0; i < n0; i++) {
                double c = cos(e, g.nodeEmbedding(i).v);
                if (c > threshold) g.addEdge(node, i, similarityType, c);
            }
        }
        return out;
    }
}
