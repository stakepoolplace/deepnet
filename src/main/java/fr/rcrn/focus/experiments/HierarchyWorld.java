package fr.rcrn.focus.experiments;

import fr.rcrn.focus.*;
import fr.rcrn.neural.ad.Mat;

import java.util.*;

/**
 * Mondes STRUCTURELS pour mesurer la navigation (E1, E2) : hiérarchies aléatoires à plusieurs parents avec relations transversales, embeddings
 * aléatoires non informatifs (seule la STRUCTURE permet de répondre). Un « domaine » = un jeu de paramètres de génération (profondeur,
 * ramification, parents supplémentaires, relations transversales, échelle des embeddings) ; les domaines de test sont plus grands.
 */
public final class HierarchyWorld {
    private HierarchyWorld() { }

    public static final String[] COMMANDS = { "IN", "OUT", "OUT2", "SIB", "REL" };
    public static final int IS_A = 0, REL = 1, SIM = 2;

    public static RelationSchema schema() {
        RelationSchema s = new RelationSchema();
        s.register("IS_A", true);
        s.register("REL", false);
        s.register("SIMILAR", false);
        return s;
    }

    public record Domain(int levels, int branch, double extraParent, double relProb, double scale) { }

    /** Domaines d'entraînement (2–3 niveaux de profondeur utiles) ou de test (plus profonds, plus ramifiés). */
    public static Domain domain(int id, boolean test) {
        Random r = new Random(7919L * (id + (test ? 1000 : 0)));
        int levels = test ? 4 + r.nextInt(2) : 3 + r.nextInt(2);
        int branch = test ? 2 + r.nextInt(3) : 2 + r.nextInt(2);
        return new Domain(levels, branch, 0.1 + 0.15 * r.nextDouble(), 0.05 + 0.15 * r.nextDouble(), 0.5 + 1.5 * r.nextDouble());
    }

    public record Episode(FocusGraph g, int focal, int cmd, Set<Integer> target, List<Set<Integer>> parents, List<Set<Integer>> children, List<Set<Integer>> lateral) { }

    public static Episode sample(Random r, Domain dom, int d, int cmd) {
        for (int attempt = 0; attempt < 500; attempt++) {
            List<Integer> level = new ArrayList<>();
            List<int[]> edges = new ArrayList<>();             // {enfant, parent}
            List<int[]> lat = new ArrayList<>();
            List<Integer> lvlOf = new ArrayList<>();
            lvlOf.add(0);
            List<Integer> frontier = new ArrayList<>(List.of(0));
            int n = 1;
            for (int l = 1; l < dom.levels(); l++) {
                List<Integer> next = new ArrayList<>();
                for (int p : frontier) {
                    int k = 1 + r.nextInt(dom.branch());
                    for (int c = 0; c < k; c++) { edges.add(new int[] { n, p }); lvlOf.add(l); next.add(n); n++; }
                }
                frontier = next;
            }
            for (int i = 1; i < n; i++) {                       // parents supplémentaires (pas un arbre)
                if (r.nextDouble() < dom.extraParent()) {
                    List<Integer> cand = new ArrayList<>();
                    for (int p = 0; p < n; p++) if (lvlOf.get(p) == lvlOf.get(i) - 1) cand.add(p);
                    int p = cand.get(r.nextInt(cand.size()));
                    boolean dup = false;
                    for (int[] e : edges) if (e[0] == i && e[1] == p) dup = true;
                    if (!dup) edges.add(new int[] { i, p });
                }
            }
            for (int i = 0; i < n; i++) if (r.nextDouble() < dom.relProb()) { int j = r.nextInt(n); if (j != i) lat.add(new int[] { i, j }); }
            List<Set<Integer>> par = new ArrayList<>(), chi = new ArrayList<>(), lt = new ArrayList<>();
            for (int i = 0; i < n; i++) { par.add(new HashSet<>()); chi.add(new HashSet<>()); lt.add(new HashSet<>()); }
            for (int[] e : edges) { par.get(e[0]).add(e[1]); chi.get(e[1]).add(e[0]); }
            for (int[] e : lat) { lt.get(e[0]).add(e[1]); lt.get(e[1]).add(e[0]); }
            int focal = r.nextInt(n);
            Set<Integer> target = new HashSet<>();
            switch (cmd) {
                case 0 -> target.addAll(chi.get(focal));
                case 1 -> target.addAll(par.get(focal));
                case 2 -> { for (int p : par.get(focal)) target.addAll(par.get(p)); }
                case 3 -> { for (int p : par.get(focal)) target.addAll(chi.get(p)); target.remove(focal); }
                default -> target.addAll(lt.get(focal));
            }
            target.remove(focal);
            if (target.isEmpty()) continue;
            FocusGraph g = new FocusGraph(schema(), d);
            for (int i = 0; i < n; i++) {
                Mat m = new Mat(1, d);
                for (int j = 0; j < d; j++) m.v[j] = r.nextGaussian() * dom.scale();
                g.addNode(m, "n" + i);
            }
            for (int[] e : edges) g.addEdge(e[0], e[1], IS_A, 1.0);
            for (int[] e : lat) g.addEdge(e[0], e[1], REL, 1.0);
            return new Episode(g, focal, cmd, target, par, chi, lt);
        }
        throw new IllegalStateException("épisode impossible");
    }
}
