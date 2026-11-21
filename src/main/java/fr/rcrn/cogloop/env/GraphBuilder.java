package fr.rcrn.cogloop.env;

import java.util.*;

/** Graphes de dependances par famille. Noeuds dans un ordre topologique ; chaque noeud non puits a un successeur (tout est ancetre du but). */
final class GraphBuilder {
    private GraphBuilder() {}

    /** Retourne preds[i] (indices < i). */
    static List<List<Integer>> build(Family f, int m, Random rng) {
        List<List<Integer>> preds = new ArrayList<>();
        switch (f) {
            case CHAIN_FORK -> chainFork(m, rng, preds);
            case LAYERED -> layered(m, rng, preds, false);
            case SKIP -> layered(Math.max(m, 7), rng, preds, true);
            case DIAMOND -> diamond(m, preds);
            case INTREE -> intree(m, rng, preds);
            case LATTICE -> lattice(m, rng, preds);
        }
        return preds;
    }

    private static void chainFork(int m, Random rng, List<List<Integer>> preds) {
        int k = 2 + rng.nextInt(2);
        int[] last = new int[k]; Arrays.fill(last, -1);
        for (int i = 0; i < m - 1; i++) {
            int lane = i < k ? i : rng.nextInt(k);
            List<Integer> p = new ArrayList<>();
            if (last[lane] >= 0) p.add(last[lane]);
            if (i >= k && rng.nextDouble() < 0.25) { int o = rng.nextInt(k); if (last[o] >= 0 && last[o] != last[lane]) p.add(last[o]); }
            preds.add(p); last[lane] = i;
        }
        Set<Integer> fin = new TreeSet<>(); for (int l : last) if (l >= 0) fin.add(l);
        preds.add(new ArrayList<>(fin));
    }

    private static void layered(int m, Random rng, List<List<Integer>> preds, boolean skip) {
        List<List<Integer>> layers = new ArrayList<>();
        int count = 0, w0 = skip ? 3 : 2 + rng.nextInt(2);
        while (count < m) {
            int rem = m - count;
            int w = layers.isEmpty() ? w0 : 1 + rng.nextInt(skip ? 3 : 3);
            w = Math.min(w, rem);
            if (rem - w == 1) w = rem; // pas de couche finale reduite a 1 orpheline
            if (rem <= 3 && !layers.isEmpty()) w = Math.min(rem, 2);
            List<Integer> layer = new ArrayList<>();
            for (int i = 0; i < w; i++) layer.add(count++);
            layers.add(layer);
        }
        for (int i = 0; i < m; i++) preds.add(new ArrayList<>());
        for (int L = 1; L < layers.size(); L++) {
            List<Integer> prev = layers.get(L - 1), cur = layers.get(L);
            Set<Integer> used = new HashSet<>();
            for (int x : cur) {
                Set<Integer> p = new TreeSet<>();
                p.add(prev.get(rng.nextInt(prev.size())));
                if (rng.nextDouble() < 0.5 && prev.size() > 1) p.add(prev.get(rng.nextInt(prev.size())));
                if (skip && L >= 2) { List<Integer> pp = layers.get(L - 2); p.add(pp.get(rng.nextInt(pp.size()))); }
                used.addAll(p); preds.get(x).addAll(p);
            }
            for (int y : prev) if (!used.contains(y)) { int x = cur.get(rng.nextInt(cur.size())); if (!preds.get(x).contains(y)) preds.get(x).add(y); }
            for (List<Integer> p : preds) Collections.sort(p);
        }
        // tout noeud d'une couche non finale doit avoir un successeur (assure ci-dessus pour L-1) ; en mode skip les noeuds L-2 peuvent en manquer
        boolean[] hasSucc = new boolean[m];
        for (List<Integer> p : preds) for (int y : p) hasSucc[y] = true;
        for (int L = 0; L < layers.size() - 1; L++) for (int y : layers.get(L)) if (!hasSucc[y]) { int x = layers.get(L + 1).get(0); preds.get(x).add(y); Collections.sort(preds.get(x)); }
    }

    private static void diamond(int m, List<List<Integer>> preds) {
        int prev = -1;
        while (preds.size() < m) {
            int rem = m - preds.size();
            if (rem >= 4) {
                int s = preds.size(); preds.add(prev < 0 ? new ArrayList<>() : new ArrayList<>(List.of(prev)));
                preds.add(new ArrayList<>(List.of(s))); preds.add(new ArrayList<>(List.of(s)));
                preds.add(new ArrayList<>(List.of(s + 1, s + 2))); prev = s + 3;
            } else {
                preds.add(prev < 0 ? new ArrayList<>() : new ArrayList<>(List.of(prev))); prev = preds.size() - 1;
            }
        }
    }

    private static void intree(int m, Random rng, List<List<Integer>> preds) {
        int leaves = Math.max(3, (m + 1) / 2);
        List<Integer> frontier = new ArrayList<>();
        for (int i = 0; i < leaves; i++) { preds.add(new ArrayList<>()); frontier.add(i); }
        while (frontier.size() > 1) {
            int take = frontier.size() >= 3 && rng.nextDouble() < 0.3 ? 3 : 2;
            List<Integer> p = new ArrayList<>(frontier.subList(0, take));
            frontier = new ArrayList<>(frontier.subList(take, frontier.size()));
            Collections.sort(p);
            preds.add(p); frontier.add(preds.size() - 1);
        }
    }

    private static void lattice(int m, Random rng, List<List<Integer>> preds) {
        int c = m >= 9 ? 3 + rng.nextInt(2) : 2 + rng.nextInt(2);
        int r = Math.max(2, (m + c - 1) / c);
        for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) {
            List<Integer> p = new ArrayList<>();
            if (i > 0) p.add((i - 1) * c + j);
            if (j > 0) p.add(i * c + j - 1);
            preds.add(p);
        }
    }
}
