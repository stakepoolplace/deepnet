package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — PROJ-01 : instrument des projections conceptuelles multidimensionnelles (directive « Première validation expérimentale de HCMT », §8).
 *
 * Monde (graine de monde) : NE = V^K entités anonymes (jetons permutés par monde), K propriétés indépendantes à V valeurs (plan factoriel complet :
 * chaque entité = un K-uplet unique). Les propriétés ne sont JAMAIS fournies au modèle ; un contexte est un ensemble de jetons de propriété anonymes
 * (permutés par monde) et désigne les propriétés pertinentes pour la similarité.
 *
 * Épisode : contexte C (1 ou 2 propriétés), sonde p, N candidats ; réponse = indice du SEUL candidat qui partage avec p les valeurs de toutes les
 * propriétés de C. Contraintes anti-raccourci : (i) au moins un distracteur a un recouvrement global (nb de valeurs partagées, toutes propriétés)
 * ≥ celui de la réponse (le « plus semblable sans contexte » échoue) ; (ii) au moins un distracteur partage avec p une propriété hors C ;
 * (iii) contexte composé : chaque propriété de C est partagée avec p par au moins un distracteur (une seule propriété ne suffit pas).
 *
 * Splits : TRAIN/VAL (contextes {0},{1},{2},{0,1},{0,2} ; paires (propriété, sonde) retenues exclues) ; TEST_PAIR (contexte simple, paire
 * (propriété, sonde) jamais vue en TRAIN : la sonde a été vue comme candidate dans ce contexte, jamais comme sonde) ; TEST_CTX (contexte
 * composé inédit {1,2}) ; TEST_N6 (6 candidats, distribution TRAIN sinon). Paires contrefactuelles : même sonde, mêmes candidats, deux contextes
 * simples, deux réponses différentes.
 */
public final class ProjWorld {
    public enum Split { TRAIN, VAL, TEST_PAIR, TEST_CTX, TEST_N6 }
    public static final int K = 3, V = 3, NE = 27, N = 4;
    /** vocabulaire : entités 0..26, propriétés 27..29, SEP 30, Q 31 */
    public static final int PROP0 = NE, SEP = NE + K, Q = NE + K + 1, VOCAB = NE + K + 2;
    public static final int[][] TRAIN_CTX = { { 0 }, { 1 }, { 2 }, { 0, 1 }, { 0, 2 } }, TEST_CTX = { { 1, 2 } };
    public static final int HELD_PER_PROP = 4;

    public static final class Episode { public int[] ctx; public int probe; public int[] cands; public int answer; public Split split;
        /** séquence de jetons : [jetons de propriété] sonde SEP cand_1 … cand_n Q */
        public int[] tokens(ProjWorld w) { int[] t = new int[ctx.length + 3 + cands.length]; int i = 0; for (int c : ctx) t[i++] = w.propTok[c]; t[i++] = w.entTok[probe]; t[i++] = SEP; for (int c : cands) t[i++] = w.entTok[c]; t[i] = Q; return t; } }

    public final long seed;
    public final int[][] val;       // val[e][k]
    public final int[] entTok, propTok; // jetons anonymes (permutés)
    public final boolean[][] held;  // held[k][e] : paire (propriété simple k, sonde e) retenue
    public ProjWorld(long seed) { this.seed = seed; Random r = new Random(seed * 1_000_003L + 17);
        val = new int[NE][K]; List<Integer> perm = new ArrayList<>(); for (int e = 0; e < NE; e++) perm.add(e); Collections.shuffle(perm, r);
        for (int i = 0; i < NE; i++) { int e = perm.get(i), x = i; for (int k = 0; k < K; k++) { val[e][k] = x % V; x /= V; } }
        // permutation des valeurs par propriété (pour que l'étiquetage ne soit pas aligné entre propriétés)
        for (int k = 0; k < K; k++) { int[] pv = { 0, 1, 2 }; for (int i = 2; i > 0; i--) { int j = r.nextInt(i + 1); int t = pv[i]; pv[i] = pv[j]; pv[j] = t; } for (int e = 0; e < NE; e++) val[e][k] = pv[val[e][k]]; }
        entTok = new int[NE]; List<Integer> et = new ArrayList<>(); for (int e = 0; e < NE; e++) et.add(e); Collections.shuffle(et, r); for (int e = 0; e < NE; e++) entTok[e] = et.get(e);
        propTok = new int[K]; List<Integer> pt = new ArrayList<>(); for (int k = 0; k < K; k++) pt.add(PROP0 + k); Collections.shuffle(pt, r); for (int k = 0; k < K; k++) propTok[k] = pt.get(k);
        held = new boolean[K][NE]; for (int k = 0; k < K; k++) { // HELD_PER_PROP sondes par propriété, une par valeur au moins
            List<Integer> es = new ArrayList<>(); for (int e = 0; e < NE; e++) es.add(e); Collections.shuffle(es, r); int[] perVal = new int[V]; int got = 0;
            for (int e : es) if (perVal[val[e][k]] == 0) { held[k][e] = true; perVal[val[e][k]]++; got++; }   // d'abord une sonde par valeur
            for (int e : es) { if (got >= HELD_PER_PROP) break; if (held[k][e]) continue; held[k][e] = true; got++; } } }

    public boolean match(int a, int b, int[] ctx) { for (int k : ctx) if (val[a][k] != val[b][k]) return false; return true; }
    public int overlap(int a, int b) { int s = 0; for (int k = 0; k < K; k++) if (val[a][k] == val[b][k]) s++; return s; }
    boolean contains(int[] c, int k) { for (int x : c) if (x == k) return true; return false; }

    public Episode gen(Random r, Split s) {
        int[] ctx = s == Split.TEST_CTX ? TEST_CTX[0] : TRAIN_CTX[r.nextInt(TRAIN_CTX.length)];
        if (s == Split.TEST_PAIR) ctx = TRAIN_CTX[r.nextInt(K)];
        int n = s == Split.TEST_N6 ? 6 : N;
        while (true) { int p = r.nextInt(NE);
            if (s == Split.TEST_PAIR) { if (!held[ctx[0]][p]) continue; }
            else if (s != Split.TEST_CTX) { boolean h = false; for (int k : ctx) h |= held[k][p]; if (h) continue; } // TRAIN/VAL/N6 : aucune propriété du contexte n'est retenue pour cette sonde
            Episode e = build(r, ctx, p, n); if (e != null) { e.split = s; return e; } } }

    Episode build(Random r, int[] ctx, int p, int n) {
        List<Integer> pos = new ArrayList<>(), neg = new ArrayList<>(); for (int e = 0; e < NE; e++) if (e != p) (match(p, e, ctx) ? pos : neg).add(e);
        for (int tries = 0; tries < 50; tries++) { int a = pos.get(r.nextInt(pos.size())); Collections.shuffle(neg, r); List<Integer> d = neg.subList(0, n - 1);
            int oa = overlap(p, a); boolean c1 = false, c2 = false; for (int x : d) { if (overlap(p, x) >= oa) c1 = true; for (int k = 0; k < K; k++) if (!contains(ctx, k) && val[x][k] == val[p][k]) c2 = true; }
            boolean c3 = true; if (ctx.length > 1) for (int k : ctx) { boolean f = false; for (int x : d) if (val[x][k] == val[p][k]) f = true; c3 &= f; } // (iii) contexte composé : chaque propriété du contexte est partagée par un distracteur
            if (!c1 || !c2 || !c3) continue; List<Integer> cs = new ArrayList<>(d); int at = r.nextInt(n); cs.add(at, a);
            Episode e = new Episode(); e.ctx = ctx.clone(); e.probe = p; e.cands = cs.stream().mapToInt(i -> i).toArray(); e.answer = at; return e; }
        return null; }

    /** paire contrefactuelle : même sonde et mêmes candidats, contextes simples k1 ≠ k2, réponses différentes (uniques dans chaque contexte). split TRAIN/VAL : paires non retenues ; TEST_PAIR : la sonde est retenue pour k1. */
    public Episode[] contextPair(Random r, Split s) {
        while (true) { int k1 = r.nextInt(K), k2 = (k1 + 1 + r.nextInt(K - 1)) % K, p = r.nextInt(NE);
            boolean h1 = held[k1][p], h2 = held[k2][p]; if (s == Split.TEST_PAIR ? !h1 : (h1 || h2)) continue;
            List<Integer> others = new ArrayList<>(); for (int e = 0; e < NE; e++) if (e != p) others.add(e); Collections.shuffle(others, r); List<Integer> cs = new ArrayList<>(others.subList(0, N));
            int m1 = -1, m2 = -1, n1 = 0, n2 = 0; for (int i = 0; i < N; i++) { if (val[cs.get(i)][k1] == val[p][k1]) { m1 = i; n1++; } if (val[cs.get(i)][k2] == val[p][k2]) { m2 = i; n2++; } }
            if (n1 != 1 || n2 != 1 || m1 == m2) continue; int[] c = cs.stream().mapToInt(i -> i).toArray();
            Episode a = new Episode(); a.ctx = new int[] { k1 }; a.probe = p; a.cands = c; a.answer = m1; a.split = s;
            Episode b = new Episode(); b.ctx = new int[] { k2 }; b.probe = p; b.cands = c.clone(); b.answer = m2; b.split = s; return new Episode[] { a, b }; } }

    // ------------------------------------------------------------------ références (n'ont pas accès au modèle)
    public int oracle(Episode e) { for (int i = 0; i < e.cands.length; i++) if (match(e.probe, e.cands[i], e.ctx)) return i; return -1; }
    /** contexte seul : ignore la sonde (choix au hasard) */
    public int refContextOnly(Episode e, Random r) { return r.nextInt(e.cands.length); }
    /** identité seule : candidat de plus grand recouvrement global avec la sonde (ignore le contexte ; égalités au hasard) */
    public int refIdentity(Episode e, Random r) { int best = -1, bo = -1, ties = 0; for (int i = 0; i < e.cands.length; i++) { int o = overlap(e.probe, e.cands[i]); if (o > bo) { bo = o; best = i; ties = 1; } else if (o == bo && r.nextInt(++ties) == 0) best = i; } return best; }
    /** propriété fixe k (ignore le contexte) : premier candidat partageant la valeur de k, sinon au hasard */
    public int refFixed(Episode e, int k, Random r) { List<Integer> m = new ArrayList<>(); for (int i = 0; i < e.cands.length; i++) if (val[e.cands[i]][k] == val[e.probe][k]) m.add(i); return m.isEmpty() ? r.nextInt(e.cands.length) : m.get(r.nextInt(m.size())); }
    /** recouvrement minimal (raccourci inverse) */
    public int refMinOverlap(Episode e, Random r) { int best = -1, bo = 99, ties = 0; for (int i = 0; i < e.cands.length; i++) { int o = overlap(e.probe, e.cands[i]); if (o < bo) { bo = o; best = i; ties = 1; } else if (o == bo && r.nextInt(++ties) == 0) best = i; } return best; }
    /** « au moins une propriété partagée » (n'importe laquelle) */
    public int refAnyMatch(Episode e, Random r) { List<Integer> m = new ArrayList<>(); for (int i = 0; i < e.cands.length; i++) if (overlap(e.probe, e.cands[i]) >= 1) m.add(i); return m.isEmpty() ? r.nextInt(e.cands.length) : m.get(r.nextInt(m.size())); }
}
