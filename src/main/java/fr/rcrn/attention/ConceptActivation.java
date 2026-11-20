package fr.rcrn.attention;

import java.util.*;

/** Activation de concepts : distribution d'attention sur des candidats, avec accès aux k plus activés. */
public final class ConceptActivation {
    public final List<String> names;
    public final double[] weights;

    public ConceptActivation(List<String> names, double[] weights) {
        this.names = names;
        this.weights = weights;
    }

    public List<String> topK(int k) {
        Integer[] idx = new Integer[names.size()];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Double.compare(weights[b], weights[a]));
        List<String> out = new ArrayList<>();
        for (int i = 0; i < Math.min(k, idx.length); i++) out.add(names.get(idx[i]));
        return out;
    }

    /** Part des k concepts les plus activés qui sont pertinents (k = nombre de concepts pertinents). */
    public double precisionAtK(Set<String> relevant) {
        List<String> top = topK(relevant.size());
        int hit = 0;
        for (String t : top) if (relevant.contains(t)) hit++;
        return relevant.isEmpty() ? 0 : (double) hit / relevant.size();
    }
}
