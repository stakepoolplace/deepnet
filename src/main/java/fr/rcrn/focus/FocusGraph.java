package fr.rcrn.focus;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Graphe conceptuel sur lequel opère le moteur de zoom : des nœuds portant un embedding [1 x d] et des arêtes typées pondérées.
 * Rien ici ne dépend du domaine : le graphe peut avoir plusieurs parents, des relations transversales et des cycles.
 * Les OPÉRATEURS de navigation (monter, descendre, se déplacer latéralement) sont dérivés de la seule structure et des types.
 */
public final class FocusGraph {
    public record Edge(int src, int dst, int type, double w) { }

    public final RelationSchema schema;
    public final int d;
    private final List<Mat> emb = new ArrayList<>();
    private final List<String> labels = new ArrayList<>();           // débogage uniquement, jamais lu par le moteur
    private final List<Edge> edges = new ArrayList<>();
    private Mat embCache;
    private Mat[] opCache;

    public FocusGraph(RelationSchema schema, int d) { this.schema = schema; this.d = d; }

    public int addNode(Mat embedding, String label) {
        if (embedding.r != 1 || embedding.c != d) throw new IllegalArgumentException("embedding attendu [1 x " + d + "]");
        for (double x : embedding.v) if (Double.isNaN(x) || Double.isInfinite(x)) throw new IllegalArgumentException("embedding non fini");
        emb.add(embedding);
        labels.add(label);
        embCache = null;
        opCache = null;
        return emb.size() - 1;
    }

    public void addEdge(int src, int dst, int type, double w) {
        if (src < 0 || dst < 0 || src >= size() || dst >= size()) throw new IllegalArgumentException("nœud inconnu");
        if (type < 0 || type >= schema.size()) throw new IllegalArgumentException("type inconnu");
        if (w < 0) throw new IllegalArgumentException("poids négatif");
        edges.add(new Edge(src, dst, type, w));
        opCache = null;
    }

    /** Nouvelle abstraction : un nœud plus GÉNÉRAL dont les constituants deviennent des cas particuliers (arêtes hiérarchiques constituant -> nouveau). */
    public int addAbstraction(Mat embedding, int[] constituents, int hierType, String label) {
        if (!schema.hierarchical(hierType)) throw new IllegalArgumentException("un type hiérarchique est requis");
        int n = addNode(embedding, label);
        for (int c : constituents) addEdge(c, n, hierType, 1.0);
        return n;
    }

    public int size() { return emb.size(); }
    public List<Edge> edges() { return Collections.unmodifiableList(edges); }
    public String label(int i) { return labels.get(i); }
    public Mat nodeEmbedding(int i) { return emb.get(i); }

    /** Embeddings des nœuds [n x d] (différentiable). */
    public Mat embeddings() {
        if (embCache == null) embCache = Ops.concatRows(emb);
        return embCache;
    }

    /** Empreinte structurelle (nœuds, arêtes, valeurs d'embeddings) : sert à vérifier que la navigation ne détruit rien. */
    public String fingerprint() {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < size(); i++) sb.append(i).append(':').append(Arrays.hashCode(emb.get(i).v)).append(';');
        for (Edge e : edges) sb.append(e.src()).append('>').append(e.dst()).append('t').append(e.type()).append('w').append(e.w()).append(';');
        return sb.toString();
    }

    /** Piles d'opérateurs constantes [R x n^2] : {haut, bas, latéral}, une ligne par type de relation, lignes normalisées (sous-stochastiques). */
    public Mat[] operatorStacks() {
        if (opCache != null) return opCache;
        int n = size(), R = schema.size();
        Mat up = new Mat(R, n * n), down = new Mat(R, n * n), lat = new Mat(R, n * n);
        for (int r = 0; r < R; r++) {
            double[][] u = new double[n][n], dn = new double[n][n], l = new double[n][n];
            for (Edge e : edges) {
                if (e.type() != r) continue;
                if (schema.hierarchical(r)) { u[e.src()][e.dst()] += e.w(); dn[e.dst()][e.src()] += e.w(); }
                else { l[e.src()][e.dst()] += e.w(); l[e.dst()][e.src()] += e.w(); }
            }
            fill(up, r, n, u);
            fill(down, r, n, dn);
            fill(lat, r, n, l);
        }
        opCache = new Mat[] { up, down, lat };
        return opCache;
    }

    private static void fill(Mat stack, int r, int n, double[][] m) {
        for (int i = 0; i < n; i++) {
            double s = 0;
            for (int j = 0; j < n; j++) s += m[i][j];
            if (s > 0) for (int j = 0; j < n; j++) stack.v[r * n * n + i * n + j] = m[i][j] / s;
        }
    }

    /** Distribution de focalisation concentrée sur un nœud. */
    public Mat oneHot(int node) {
        Mat f = new Mat(1, size());
        f.v[node] = 1.0;
        return f;
    }
}
