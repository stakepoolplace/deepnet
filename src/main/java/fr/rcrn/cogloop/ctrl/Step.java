package fr.rcrn.cogloop.ctrl;

/**
 * Une decision : uniquement des FAITS observes (flux d'evenements -> memoire structuree) et leurs relations brutes (graphe des
 * prerequis de l'enonce). Aucun champ n'encode « tache prete », « tache necessaire », distance au but, plan ou chemin critique.
 * Disposition des logits : 0 = WAIT ; 1+2i+m = START(i,m) ; 1+2N+i = ABORT(i).
 */
public final class Step {
    public final int n;                 // taches
    public final double[][] nodes;      // n x NODE_F
    public final double[] global;       // GLOBAL_F
    public final int[][] preds, succs;  // relations brutes de l'enonce (indices de taches)
    public final boolean[] valid;       // masque d'actions syntaxiquement bien formees (+ memoire des rejets observes), longueur 1+3n
    public final boolean first;         // premier pas de l'episode
    public final int time;
    // ---- etiquettes (entrainement uniquement ; null a l'inference) ----
    public double[] target;             // distribution sur les logits (somme 1) ou null
    public double[] ready;              // 2n : l'executeur accepterait START(i,m) maintenant (cible de l'hypothese) ou null
    public boolean teacherFound;
    public int expert = -1;             // premiere action executable du plan (collecte experte)

    public static final int NODE_F = 21, GLOBAL_F = 30;

    public Step(int n, double[][] nodes, double[] global, int[][] preds, int[][] succs, boolean[] valid, boolean first, int time) {
        this.n = n; this.nodes = nodes; this.global = global; this.preds = preds; this.succs = succs; this.valid = valid; this.first = first; this.time = time;
    }
    public int logits() { return 1 + 3 * n; }
    public static int startIndex(int i, int m) { return 1 + 2 * i + m; }
    public int abortIndex(int i) { return 1 + 2 * n + i; }
}
