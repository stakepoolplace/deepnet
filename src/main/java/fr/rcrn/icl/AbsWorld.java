package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — ABS-01 : instrument séquentiel « motifs fonctionnels réutilisables » (PREREGISTRATION_V21_ABS01.md).
 * Séquence : [BOS, type, lettres de K motifs concaténés, ANS]. Chaque motif est réalisé par un mot de code (1–2 variantes de longueurs différentes, code préfixe-libre :
 * la segmentation est déterminée en ligne). Chaque motif a un effet = une permutation de S3 ; la réponse = produit ordonné des effets (non commutatif, 6 classes).
 * Aucune lettre isolée ne porte d'effet : les motifs sont des unités qu'il faut découvrir. Structures à plusieurs échelles : lettres dans un motif ; chaîne markovienne motif→motif
 * dépendant du type global (jeton de début) ; produit sur toute la séquence. Paires ordonnées retenues (jamais adjacentes à l'entraînement) pour les compositions inédites.
 * Paires « ressemblantes » : mots de code à distance de Hamming 1, effets différents. Références symboliques exactes : analyseur par trie (non fourni aux conditions autonomes).
 */
public final class AbsWorld {
    static final int NL = 10, BOS = 10, ANS = 11, T0 = 12, T1 = 13, VOC = 14, NM = 12, NS3 = 6, MAXLEN = 64, NSUCC = 6;
    static final int[][] PERMS = { {0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0} };
    static final int[][] COMP = new int[6][6];
    static { for (int a = 0; a < 6; a++) for (int b = 0; b < 6; b++) { int[] r = new int[3]; for (int x = 0; x < 3; x++) r[x] = PERMS[b][PERMS[a][x]]; for (int c = 0; c < 6; c++) if (Arrays.equals(PERMS[c], r)) COMP[a][b] = c; } }

    /** Lexique : fixé par lexSeed. */
    static final class Lex {
        final List<int[]> code = new ArrayList<>(); final List<Integer> motifOfCode = new ArrayList<>();
        final List<List<Integer>> variants = new ArrayList<>(); final int[] effect = new int[NM];
        final int[][][] succ = new int[2][NM][]; final boolean[][] held = new boolean[NM][NM]; final List<int[]> heldList = new ArrayList<>();
        final int[][] lookalike = new int[4][2];            // paires de motifs dont une variante est à distance de Hamming 1
        final int[][] trie = new int[2048][NL]; int nodes = 1; final int[] leaf = new int[2048];
        Lex(long lexSeed) {
            Random r = new Random(lexSeed * 7919 + 13); for (int m = 0; m < NM; m++) variants.add(new ArrayList<>());
            for (int[] t : trie) Arrays.fill(t, -1); Arrays.fill(leaf, -1);
            // effets : deux motifs par permutation, ordre aléatoire
            List<Integer> es = new ArrayList<>(); for (int i = 0; i < NM; i++) es.add(i % 6); Collections.shuffle(es, r); for (int m = 0; m < NM; m++) effect[m] = es.get(m);
            // paires ressemblantes : (m, m+1) pour m = 0,2,4,6 ; effets forcés différents
            for (int k = 0; k < 4; k++) { lookalike[k][0] = 2 * k; lookalike[k][1] = 2 * k + 1; if (effect[2 * k] == effect[2 * k + 1]) { for (int m = 0; m < NM; m++) if (effect[m] != effect[2 * k] && m != 2 * k) { int t = effect[m]; effect[m] = effect[2 * k + 1]; effect[2 * k + 1] = t; break; } } }
            for (int k = 0; k < 4; k++) if (effect[2 * k] == effect[2 * k + 1]) throw new IllegalStateException("effets des paires ressemblantes");
            // mots de code premiers
            for (int m = 0; m < NM; m++) { int len = 2 + r.nextInt(4); add(m, fresh(r, len)); }
            // variantes ressemblantes : variante 1 du motif impair = variante 1 du motif pair avec une lettre changée
            for (int k = 0; k < 4; k++) { int a = 2 * k, b = 2 * k + 1; remove(b, 0); int[] base = code.get(variants.get(a).get(0)); int[] w = null;
                for (int tries = 0; tries < 500 && w == null; tries++) { int[] c = base.clone(); int p = r.nextInt(c.length); int nl; do nl = r.nextInt(NL); while (nl == c[p]); c[p] = nl; if (prefixFree(c)) w = c; }
                if (w == null) throw new IllegalStateException("variante ressemblante"); add(b, w); }
            // secondes variantes (longueur différente) pour 6 motifs
            for (int m = 0; m < NM; m += 2) { int len0 = code.get(variants.get(m).get(0)).length; int len; do len = 2 + r.nextInt(4); while (len == len0); add(m, fresh(r, len)); }
            // transitions autorisées par type : 3 successeurs ; paires retenues : jamais adjacentes ni sous le type 0 ni sous le type 1
            for (int ty = 0; ty < 2; ty++) for (int m = 0; m < NM; m++) { List<Integer> o = new ArrayList<>(); for (int j = 0; j < NM; j++) o.add(j); Collections.shuffle(o, r); { succ[ty][m] = new int[NSUCC]; for (int q = 0; q < NSUCC; q++) succ[ty][m][q] = o.get(q); } }
            int nh = 0; for (int tries = 0; tries < 10000 && nh < 10; tries++) { int i = r.nextInt(NM), j = r.nextInt(NM); if (i == j || held[i][j]) continue; boolean allowed = false; for (int ty = 0; ty < 2; ty++) for (int s : succ[ty][i]) if (s == j) allowed = true; if (allowed) continue; held[i][j] = true; heldList.add(new int[] { i, j }); nh++; }
            if (nh < 10) throw new IllegalStateException("paires retenues"); }
        int[] fresh(Random r, int len) { for (int t = 0; t < 2000; t++) { int[] c = new int[len]; for (int i = 0; i < len; i++) c[i] = r.nextInt(NL); if (prefixFree(c) && !exists(c)) return c; } throw new IllegalStateException("mot de code"); }
        boolean exists(int[] c) { for (int[] w : code) if (Arrays.equals(w, c)) return true; return false; }
        boolean prefixFree(int[] c) { for (int[] w : code) { int n = Math.min(w.length, c.length); boolean pre = true; for (int i = 0; i < n; i++) if (w[i] != c[i]) { pre = false; break; } if (pre) return false; } return true; }
        void add(int m, int[] c) { code.add(c); motifOfCode.add(m); variants.get(m).add(code.size() - 1); }
        void remove(int m, int idx) { int ci = variants.get(m).get(idx); code.set(ci, new int[] { -1 }); motifOfCode.set(ci, -1); variants.get(m).remove(idx); }
        /** (re)construit le trie à partir des mots de code vivants. */
        void finish() { nodes = 1; for (int[] t : trie) Arrays.fill(t, -1); Arrays.fill(leaf, -1); for (int ci = 0; ci < code.size(); ci++) { int m = motifOfCode.get(ci); if (m < 0) continue; int n = 0; for (int x : code.get(ci)) { if (trie[n][x] < 0) trie[n][x] = nodes++; n = trie[n][x]; } leaf[n] = m; } }
    }

    static final class Ex { int[] tok; int[] motifs, variantCode; boolean[] end; int[] segEnd; int[] state; int answer, type, K; boolean hasHeld, hasLook;
        int n() { return tok.length; } }

    final Lex lex;
    AbsWorld(long lexSeed) { lex = new Lex(lexSeed); lex.finish(); }

    int apply(int s, int motif) { return COMP[s][lex.effect[motif]]; }
    Ex render(int type, int[] motifs, int[] variantChoice) {
        Ex e = new Ex(); e.type = type; e.K = motifs.length; e.motifs = motifs.clone(); e.variantCode = new int[motifs.length]; List<Integer> t = new ArrayList<>(); t.add(BOS); t.add(type == 0 ? T0 : T1);
        List<Integer> endpos = new ArrayList<>(); e.state = new int[motifs.length]; int s = 0;
        for (int k = 0; k < motifs.length; k++) { List<Integer> v = lex.variants.get(motifs[k]); int ci = v.get(variantChoice[k] % v.size()); e.variantCode[k] = ci; for (int x : lex.code.get(ci)) t.add(x); endpos.add(t.size() - 1); s = apply(s, motifs[k]); e.state[k] = s; }
        t.add(ANS); e.tok = new int[t.size()]; for (int i = 0; i < e.tok.length; i++) e.tok[i] = t.get(i); e.end = new boolean[e.tok.length]; e.segEnd = new int[endpos.size()]; for (int k = 0; k < endpos.size(); k++) { e.end[endpos.get(k)] = true; e.segEnd[k] = endpos.get(k); }
        e.answer = s; for (int k = 0; k + 1 < motifs.length; k++) if (lex.held[motifs[k]][motifs[k + 1]]) e.hasHeld = true;
        for (int k = 0; k < 4; k++) for (int x : motifs) if (x == lex.lookalike[k][0] || x == lex.lookalike[k][1]) e.hasLook = true; return e; }
    /** mode : 0 entraînement/IID (aucune paire retenue adjacente) ; 1 COMP (≥ 1 paire retenue adjacente forcée) ; 2 LONG (K 6–8, sans paire retenue) ; 3 LOOK (≥ 1 motif d'une paire ressemblante, hors paire retenue). */
    Ex gen(Random r, int mode, int kmin, int kmax) {
        int type = r.nextInt(2); int K = mode == 2 ? 6 + r.nextInt(NSUCC) : kmin + r.nextInt(kmax - kmin + 1);
        while (true) { int[] ms = new int[K]; ms[0] = r.nextInt(NM); for (int k = 1; k < K; k++) ms[k] = lex.succ[type][ms[k - 1]][r.nextInt(NSUCC)];
            if (mode == 1) { if (K < 2) continue; int p = r.nextInt(K - 1); int[] h = lex.heldList.get(r.nextInt(lex.heldList.size())); ms[p] = h[0]; ms[p + 1] = h[1]; for (int k = p + 2; k < K; k++) ms[k] = lex.succ[type][ms[k - 1]][r.nextInt(NSUCC)]; for (int k = p - 1; k >= 0; k--) { /* amont libre : on le régénère de façon à rester sur la chaîne vers ms[k+1] si possible */ List<Integer> c = new ArrayList<>(); for (int m = 0; m < NM; m++) for (int s : lex.succ[type][m]) if (s == ms[k + 1]) c.add(m); ms[k] = c.isEmpty() ? r.nextInt(NM) : c.get(r.nextInt(c.size())); } }
            int[] vc = new int[K]; for (int k = 0; k < K; k++) vc[k] = r.nextInt(2); Ex e = render(type, ms, vc);
            boolean ok = mode == 1 ? e.hasHeld : mode == 3 ? (e.hasLook && !e.hasHeld) : !e.hasHeld; if (mode == 0 && e.hasHeld) ok = false; if (ok) return e; } }
    Ex gen(Random r, int mode) { return gen(r, mode, 2, 5); }

    /** Référence symbolique exacte : analyse par trie, produit des effets. -1 si non analysable. */
    int solve(int[] tok) { int s = 0, n = 0; for (int i = 2; i < tok.length - 1; i++) { int nx = lex.trie[n][tok[i]]; if (nx < 0) return -1; n = nx; if (lex.leaf[n] >= 0) { s = COMP[s][lex.effect[lex.leaf[n]]]; n = 0; } } return n == 0 ? s : -1; }
    /** Réécriture d'un exemple avec d'autres variantes (même séquence de motifs). */
    Ex reVariant(Ex e, Random r) { int[] vc = new int[e.K]; for (int k = 0; k < e.K; k++) vc[k] = r.nextInt(2); return render(e.type, e.motifs, vc); }
    /** Remplace le motif d'indice k par `m` (même type), variantes tirées. */
    Ex replace(Ex e, int k, int m, Random r) { int[] ms = e.motifs.clone(); ms[k] = m; int[] vc = new int[e.K]; for (int i = 0; i < e.K; i++) vc[i] = r.nextInt(2); return render(e.type, ms, vc); }

    /** Audit d'identifiabilité (aucune condition n'a accès à ces statistiques). */
    String audit(int N) {
        Random r = new Random(1); StringBuilder sb = new StringBuilder(); List<Ex> es = new ArrayList<>(); for (int i = 0; i < N; i++) es.add(gen(r, 0));
        int[] cls = new int[NS3]; for (Ex e : es) cls[e.answer]++; sb.append("répartition des réponses (IID) : ").append(Arrays.toString(cls)).append("\n");
        int sok = 0; for (Ex e : es) if (solve(e.tok) == e.answer) sok++; sb.append(String.format("référence symbolique (trie + produit) : %.4f%n", (double) sok / N));
        sb.append(String.format("majorité : %.3f%n", Arrays.stream(cls).max().getAsInt() / (double) N));
        sb.append(String.format("type + K seulement : %.3f%n", mlAcc(es, e -> e.type + "," + e.K)));
        sb.append(String.format("premier motif + dernier motif : %.3f%n", mlAcc(es, e -> e.motifs[0] + "," + e.motifs[e.K - 1])));
        sb.append(String.format("sac de motifs (comptes, sans ordre) : %.3f%n", mlAcc(es, e -> { int[] c = new int[NM]; for (int m : e.motifs) c[m]++; return Arrays.toString(c); })));
        sb.append(String.format("signature (signe du produit) seulement : %.3f%n", mlAcc(es, e -> { int s = 0; for (int m : e.motifs) s += (lex.effect[m] == 0 || lex.effect[m] == 3 || lex.effect[m] == 4) ? 0 : 1; return "" + (s % 2); })));
        sb.append(String.format("deux derniers motifs : %.3f%n", mlAcc(es, e -> e.motifs[e.K - 1] + "," + (e.K > 1 ? e.motifs[e.K - 2] : -1))));
        int heldIn = 0; for (Ex e : es) if (e.hasHeld) heldIn++; sb.append("exemples d'entraînement contenant une paire retenue : ").append(heldIn).append(" (doit valoir 0)\n");
        int c1 = 0, cl = 0, cc = 0; Random q = new Random(2); for (int i = 0; i < 2000; i++) { if (gen(q, 1).hasHeld) c1++; if (gen(q, 3).hasLook) cl++; if (solve(gen(q, 2).tok) >= 0) cc++; } sb.append("COMP contient une paire retenue : ").append(c1).append("/2000 ; LOOK contient une paire ressemblante : ").append(cl).append("/2000 ; LONG analysable : ").append(cc).append("/2000\n");
        return sb.toString(); }
    interface Key { String of(Ex e); }
    static double mlAcc(List<Ex> es, Key k) { Map<String, int[]> t = new HashMap<>(); int[] glob = new int[NS3]; for (int i = 0; i < es.size(); i += 2) { Ex e = es.get(i); t.computeIfAbsent(k.of(e), x -> new int[NS3])[e.answer]++; glob[e.answer]++; }
        int gm = 0; for (int c = 1; c < NS3; c++) if (glob[c] > glob[gm]) gm = c; int ok = 0, n = 0; for (int i = 1; i < es.size(); i += 2) { Ex e = es.get(i); int[] c = t.get(k.of(e)); int b = gm; if (c != null) { b = 0; for (int j = 1; j < NS3; j++) if (c[j] > c[b]) b = j; } n++; if (b == e.answer) ok++; } return (double) ok / n; }

    // ---- organisations développementales à contenu identique (D0 mélange, D1 curriculum sur K, D2 répétition avec variation, D3 comparaison de paires minimales) ----
    static final class Unit { Ex e1, e2, e3; }
    Unit unit(Random r, int kmin, int kmax) { Ex e1 = gen(r, 0, kmin, kmax); Unit u = new Unit(); u.e1 = e1; u.e2 = reVariant(e1, r);
        // paire minimale : remplacer un motif par un motif d'effet différent (de préférence ressemblant) ; même type et mêmes autres motifs
        for (int t = 0; t < 200; t++) { int k = r.nextInt(e1.K); int m = r.nextInt(NM); for (int[] lp : lex.lookalike) { if (lp[0] == e1.motifs[k]) m = lp[1]; else if (lp[1] == e1.motifs[k]) m = lp[0]; } if (r.nextInt(3) == 0) m = r.nextInt(NM); Ex f = replace(e1, k, m, r); if (f.answer != e1.answer && !f.hasHeld) { u.e3 = f; return u; } }
        return unit(r, kmin, kmax); }
    static List<Ex> organize(List<Unit> pool, String org, Random r) { List<Ex> out = new ArrayList<>(); List<Unit> us = new ArrayList<>(pool);
        switch (org) {
            case "D1": us.sort(Comparator.comparingInt(u -> u.e1.K)); for (Unit u : us) { out.add(u.e1); out.add(u.e2); out.add(u.e3); } return out;
            case "D2": { List<Ex> rest = new ArrayList<>(); Collections.shuffle(us, r); for (Unit u : us) { out.add(u.e1); out.add(u.e2); rest.add(u.e3); } Collections.shuffle(rest, r); out.addAll(rest); return out; }
            case "D3": { List<Ex> rest = new ArrayList<>(); Collections.shuffle(us, r); for (Unit u : us) { out.add(u.e1); out.add(u.e3); rest.add(u.e2); } Collections.shuffle(rest, r); out.addAll(rest); return out; }
            case "D2B": case "D3B": case "D2L": case "D3L": { List<Ex> rest = new ArrayList<>(); Collections.shuffle(us, r); boolean d2 = org.startsWith("D2"); int ch = org.endsWith("L") ? 32 : 16; for (int i = 0; i < us.size(); i += ch) { int j = Math.min(us.size(), i + ch); for (int k = i; k < j; k++) out.add(us.get(k).e1); for (int k = i; k < j; k++) out.add(d2 ? us.get(k).e2 : us.get(k).e3); for (int k = i; k < j; k++) rest.add(d2 ? us.get(k).e3 : us.get(k).e2); } Collections.shuffle(rest, r); out.addAll(rest); return out; }
            default: for (Unit u : us) { out.add(u.e1); out.add(u.e2); out.add(u.e3); } Collections.shuffle(out, r); return out; } }
}
