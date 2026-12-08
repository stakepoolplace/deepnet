package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — SEG-04 : proposition statistique de candidats + sélection fonctionnelle, opérateur TREE (parenthésages aléatoires) commun (PREREGISTRATION_V21_SEG04*.md).
 * Monde : lexique AbsWorld (mots de code préfixe-libres → effets S3), flux de lettres non délimités + état initial x0 observable. L'environnement EXÉCUTE n'importe quelle chaîne
 * de lettres depuis un état (décodage robuste : une lettre non décodable réinitialise le tampon ; un mot incomplet n'a aucun effet). Aucune frontière ni identité n'est fournie
 * au réseau hors du contrôle privilégié S4.
 * Tâches : T1 conséquence d'un flux (x0 + flux → état final) ; T2 expérience sur fragment : l'agent applique isolément un fragment de SON découpage (1–2 unités) depuis un état et
 * observe le résultat (objectif construit depuis les observations) ; T3 (évaluation, non entraînée) : dans un flux, choisir le fragment qui mène d'un état de départ à un but —
 * exige de localiser une unité fonctionnelle dans un flux non délimité (non réductible à T1 à un mot).
 * Unités : bibliothèque de chaînes (lettres toujours présentes) ; découpage glouton par plus long appariement ; chaque unité a un plongement appris ; TREE compose [x0, unités].
 * Conditions : S0 lettres seules ; S1 candidats statistiques (variété d'accesseurs) sans sélection ; S2 statistiques + sélection fonctionnelle ; S3 candidats aléatoires (nombre et
 * longueurs appariés) + sélection ; S4 mots exacts (privilégié) ; contrôles de validation : SEQ (une unité = la séquence entière, encodeur récurrent) ; W2 (mots exacts + paires de
 * mots adjacentes, privilégié).
 * Sélection fonctionnelle : utilité d'une unité = hausse de la perte (T1 + T2) sur des expériences de VALIDATION indépendantes quand l'unité est retirée et le flux redécoupé ;
 * abandon si utilité ≤ 0. Interface développementale (garder, modifier, fusionner, subdiviser, réviser le domaine, abandonner) : classe Lib.
 */
public final class Seg05 {
    static final int D = AbsNet.D, NLET = AbsWorld.NL, CAP = 640;
    static final int[] HELD_MOTIFS = { 0, 2, 4 };
    static Mat lnc(Mat x) { return AbsNet.lnc(x); }

    // ================================================================ monde
    final AbsWorld w; final Set<Integer> heldCodes = new HashSet<>(); final List<int[]> trueWords = new ArrayList<>(); final List<int[]> heldWords = new ArrayList<>();
    Seg05(long lex) { w = new AbsWorld(lex); for (int m : HELD_MOTIFS) if (w.lex.variants.get(m).size() > 1) heldCodes.add(w.lex.variants.get(m).get(1));
        for (int ci = 0; ci < w.lex.code.size(); ci++) { if (w.lex.motifOfCode.get(ci) < 0) continue; (heldCodes.contains(ci) ? heldWords : trueWords).add(w.lex.code.get(ci)); } }
    /** exécution robuste d'une chaîne de lettres depuis l'état s. */
    int exec(int s, int[] L, int from, int to) { int n = 0; for (int i = from; i < to; i++) { int nx = w.lex.trie[n][L[i]]; if (nx < 0) { n = 0; nx = w.lex.trie[0][L[i]]; if (nx < 0) continue; } n = nx; if (w.lex.leaf[n] >= 0) { s = AbsWorld.COMP[s][w.lex.effect[w.lex.leaf[n]]]; n = 0; } } return s; }
    static int[] letters(AbsWorld.Ex e) { return Arrays.copyOfRange(e.tok, 2, e.tok.length - 1); }
    static boolean[] trueEnds(AbsWorld.Ex e) { boolean[] b = new boolean[e.n() - 3]; for (int j = 0; j < b.length; j++) b[j] = e.end[j + 2]; return b; }
    boolean usesHeld(AbsWorld.Ex e) { for (int k = 0; k < e.K; k++) if (heldCodes.contains(e.variantCode[k])) return true; return false; }
    AbsWorld.Ex trainable(AbsWorld.Ex e) { if (!usesHeld(e)) return e; int[] vc = new int[e.K]; for (int k = 0; k < e.K; k++) vc[k] = heldCodes.contains(e.variantCode[k]) ? 0 : w.lex.variants.get(e.motifs[k]).indexOf(e.variantCode[k]); return w.render(e.type, e.motifs, vc); }
    /** flux contenant au moins une variante retenue (nouvelles réalisations). */
    AbsWorld.Ex withHeld(Random r, int kmin, int kmax) { while (true) { AbsWorld.Ex e = w.gen(r, 0, kmin, kmax); int[] vc = new int[e.K]; boolean any = false; for (int k = 0; k < e.K; k++) { vc[k] = w.lex.variants.get(e.motifs[k]).indexOf(e.variantCode[k]); for (int m : HELD_MOTIFS) if (e.motifs[k] == m && w.lex.variants.get(m).size() > 1) { vc[k] = 1; any = true; } } if (any) return w.render(e.type, e.motifs, vc); } }

    // ================================================================ bibliothèque d'unités (interface développementale)
    static final class Lib { final List<int[]> seq = new ArrayList<>(); final Map<String, Integer> idx = new HashMap<>(); final List<Boolean> active = new ArrayList<>(); final List<Set<Integer>> domain = new ArrayList<>(); final List<String> origin = new ArrayList<>(); int maxLen = 1;
        Lib() { for (int l = 0; l < NLET; l++) add(new int[] { l }, "lettre"); }
        int add(int[] s, String orig) { String k = Arrays.toString(s); Integer e = idx.get(k); if (e != null) { active.set(e, true); return e; } if (seq.size() >= CAP) throw new IllegalStateException("capacité"); seq.add(s.clone()); idx.put(k, seq.size() - 1); active.add(true); domain.add(null); origin.add(orig); maxLen = Math.max(maxLen, s.length); return seq.size() - 1; }
        boolean isLetter(int u) { return seq.get(u).length == 1; }
        /** abandonner (les lettres ne le sont jamais : repli). */
        void abandon(int u) { if (!isLetter(u)) active.set(u, false); }
        /** garder (réactiver). */
        void keep(int u) { active.set(u, true); }
        /** fusionner deux unités en une unité composée (ajoutée, active). */
        int merge(int a, int b) { int[] s = new int[seq.get(a).length + seq.get(b).length]; System.arraycopy(seq.get(a), 0, s, 0, seq.get(a).length); System.arraycopy(seq.get(b), 0, s, seq.get(a).length, seq.get(b).length); return add(s, "fusion"); }
        /** subdiviser une unité en deux à la position k (l'unité d'origine est abandonnée). */
        int[] split(int u, int k) { int[] s = seq.get(u); if (k <= 0 || k >= s.length) throw new IllegalArgumentException("k"); int a = add(Arrays.copyOfRange(s, 0, k), "subdivision"), b = add(Arrays.copyOfRange(s, k, s.length), "subdivision"); abandon(u); return new int[] { a, b }; }
        /** réviser le domaine : l'unité n'est appariée que si l'unité précédente du découpage appartient à `prev` (−1 = début de flux) ; null = partout. */
        void revise(int u, Set<Integer> prev) { domain.set(u, prev == null ? null : new HashSet<>(prev)); }
        /** découpage glouton par plus long appariement parmi les unités actives ; renvoie les identifiants d'unités et remplit ends (fin de chaque unité, exclusive). */
        int[] parse(int[] L, int from, int to, List<Integer> ends, int exclude) { List<Integer> out = new ArrayList<>(); int i = from, prev = -1;
            while (i < to) { int best = -1; for (int len = Math.min(maxLen, to - i); len >= 1; len--) { Integer u = idx.get(Arrays.toString(Arrays.copyOfRange(L, i, i + len))); if (u == null || u == exclude || !active.get(u)) continue; Set<Integer> dm = domain.get(u); if (dm != null && !dm.contains(prev)) continue; best = u; break; }
                if (best < 0) best = idx.get("[" + L[i] + "]"); out.add(best); i += seq.get(best).length; if (ends != null) ends.add(i); prev = best; }
            return out.stream().mapToInt(x -> x).toArray(); }
        int activeCandidates() { int n = 0; for (int u = 0; u < seq.size(); u++) if (active.get(u) && !isLetter(u)) n++; return n; } }

    // ================================================================ propositions
    /** variété d'accesseurs (min des voisins gauches/droits distincts), compte ≥ 3, longueurs 2–8 ; meilleurs N. */
    static List<int[]> statCandidates(List<int[]> corpus, int N) { Map<String, int[]> cnt = new HashMap<>(); Map<String, Set<Integer>> lft = new HashMap<>(), rgt = new HashMap<>(); Map<String, int[]> seqOf = new HashMap<>();
        for (int[] L : corpus) for (int i = 0; i < L.length; i++) for (int len = 2; len <= 8 && i + len <= L.length; len++) { int[] s = Arrays.copyOfRange(L, i, i + len); String k = Arrays.toString(s); seqOf.putIfAbsent(k, s); cnt.computeIfAbsent(k, z -> new int[1])[0]++; lft.computeIfAbsent(k, z -> new HashSet<>()).add(i == 0 ? -1 : L[i - 1]); rgt.computeIfAbsent(k, z -> new HashSet<>()).add(i + len == L.length ? -1 : L[i + len]); }
        List<String> keys = new ArrayList<>(); for (String k : cnt.keySet()) if (cnt.get(k)[0] >= 3) keys.add(k);
        keys.sort((x, y) -> { int ax = Math.min(lft.get(x).size(), rgt.get(x).size()), ay = Math.min(lft.get(y).size(), rgt.get(y).size()); if (ax != ay) return ay - ax; if (cnt.get(y)[0] != cnt.get(x)[0]) return cnt.get(y)[0] - cnt.get(x)[0]; return x.compareTo(y); });
        List<int[]> out = new ArrayList<>(); for (int i = 0; i < Math.min(N, keys.size()); i++) out.add(seqOf.get(keys.get(i))); return out; }
    /** candidats aléatoires : sous-chaînes du corpus à positions uniformes, longueurs tirées de la distribution de `like`. */
    static List<int[]> randCandidates(List<int[]> corpus, List<int[]> like, Random r) { Set<String> seen = new HashSet<>(); List<int[]> out = new ArrayList<>(); int guard = 0;
        while (out.size() < like.size() && guard++ < 100000) { int len = like.get(r.nextInt(like.size())).length; int[] L = corpus.get(r.nextInt(corpus.size())); if (L.length < len) continue; int i = r.nextInt(L.length - len + 1); int[] s = Arrays.copyOfRange(L, i, i + len); if (seen.add(Arrays.toString(s))) out.add(s); } return out; }
    double recall(List<int[]> cands) { Set<String> c = new HashSet<>(); for (int[] s : cands) c.add(Arrays.toString(s)); int n = 0; for (int[] t : trueWords) if (c.contains(Arrays.toString(t))) n++; return (double) n / trueWords.size(); }
    boolean isTrueWord(int[] s) { for (int[] t : trueWords) if (Arrays.equals(t, s)) return true; for (int[] t : heldWords) if (Arrays.equals(t, s)) return true; return false; }

    // ================================================================ modèle
    static final class Model { final Seg05 W; final String cond; final Lib lib = new Lib(); final ParamStore psU = new ParamStore(), psO = new ParamStore(); final Embedding U, X0, rl; final Mlp cmp; final Linear out, rx, rs;
        long compose = 0, envQueries = 0, t1 = 0, t2 = 0;
        Model(Seg05 W, String cond, long seed) { this.W = W; this.cond = cond; Random r = new Random(seed * 131 + 7); U = new Embedding(psU, "units", CAP, D, r); X0 = new Embedding(psO, "x0", 6, D, r); cmp = new Mlp(psO, "cmp", 2 * D, 128, D, r); out = new Linear(psO, "out", D, 6, r);
            rl = new Embedding(psO, "rl", NLET, 16, r); rx = new Linear(psO, "rx", 16, D, r); rs = new Linear(psO, "rs", D, D, r); }
        boolean seq() { return cond.equals("SEQ"); }
        Mat leaf(int u) { return lnc(U.lookup(u)); }
        Mat comp(Mat a, Mat b) { compose++; return lnc(cmp.forward(Ops.concatCols(Arrays.asList(a, b)))); }
        Mat tree(List<Mat> xs, int lo, int hi, Random r) { if (hi - lo == 1) return xs.get(lo); int k = r == null ? (lo + hi) / 2 : lo + 1 + r.nextInt(hi - lo - 1); return comp(tree(xs, lo, k, r), tree(xs, k, hi, r)); }
        /** encodeur récurrent (contrôle SEQ : la séquence entière est une unité). */
        Mat rnn(int[] L, int from, int to) { Mat s = Ops.constant(new double[1][D]); for (int i = from; i < to; i++) s = Ops.tanh(Ops.add(rx.forward(rl.lookup(L[i])), rs.forward(s))); return lnc(s); }
        /** représentation de x0 suivi de la chaîne L[from,to) découpée par la bibliothèque (exclude = unité retirée, −1 sinon). */
        Mat forward(int x0, int[] L, int from, int to, Random r, int exclude) { List<Mat> xs = new ArrayList<>(); xs.add(lnc(X0.lookup(x0))); if (seq()) xs.add(rnn(L, from, to)); else for (int u : lib.parse(L, from, to, null, exclude)) xs.add(leaf(u)); return tree(xs, 0, xs.size(), r); }
        Mat lossOn(int x0, int[] L, int from, int to, int target, Random r, int exclude) { return Ops.crossEntropyRows(out.forward(forward(x0, L, from, to, r, exclude)), new int[] { target }); }
        int predict(int x0, int[] L, int from, int to, Random r) { Tape.reset(); Mat lg = out.forward(forward(x0, L, from, to, r, -1)); int b = 0; for (int j = 1; j < 6; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; return b; }
        double probOf(int x0, int[] L, int from, int to, int goal) { Tape.reset(); Mat p = Ops.softmaxRows(out.forward(forward(x0, L, from, to, null, -1))); return p.get(0, goal); }
        /** fragment d'expérience T2 : 1–2 unités consécutives du découpage du modèle (SEQ : 1–2 tiers du flux). */
        int[] span(int[] L, Random r) { if (seq()) { int a = r.nextInt(L.length), b = Math.min(L.length, a + 1 + r.nextInt(Math.max(1, L.length / 2))); return new int[] { a, b }; } List<Integer> ends = new ArrayList<>(); lib.parse(L, 0, L.length, ends, -1); int j = r.nextInt(ends.size()), k = Math.min(ends.size() - 1, j + r.nextInt(2)); return new int[] { j == 0 ? 0 : ends.get(j - 1), ends.get(k) }; } }

    // ================================================================ entraînement
    static final class Item { int x0, from, to, target; int[] L; boolean t2; }
    Item t1Item(Random r, int kmin, int kmax) { Item it = new Item(); AbsWorld.Ex e = trainable(w.gen(r, 0, kmin, kmax)); it.L = letters(e); it.x0 = r.nextInt(6); it.from = 0; it.to = it.L.length; it.target = exec(it.x0, it.L, 0, it.L.length); return it; }
    Item t2Item(Model m, Random r, int kmin, int kmax) { Item it = new Item(); AbsWorld.Ex e = trainable(w.gen(r, 0, kmin, kmax)); it.L = letters(e); int[] sp = m.span(it.L, r); it.from = sp[0]; it.to = sp[1]; it.x0 = r.nextInt(6); it.target = exec(it.x0, it.L, it.from, it.to); it.t2 = true; m.envQueries++; return it; }
    static void step(ParamStore ps, int n, double lr) { ps.scaleGrad(1.0 / n); ps.clipGlobalNorm(1.0); if (!ps.allFinite()) throw new IllegalStateException("non fini"); ps.adamStep(lr); }
    void train(Model m, int upd, Random r, int stepOffset, boolean unitsOnly, List<Item> fixedPool) { for (int st = 0; st < upd; st++) { m.psU.zeroGrad(); m.psO.zeroGrad(); int n = 0;
            for (int b = 0; b < 32; b++) { Item it = fixedPool != null ? fixedPool.get(r.nextInt(fixedPool.size())) : t1Item(r, 1, 4); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; if (!it.t2) m.t1++; else m.t2++; }
            if (fixedPool == null) for (int b = 0; b < 16; b++) { Item it = t2Item(m, r, 1, 4); Tape.reset(); Tape.backward(m.lossOn(it.x0, it.L, it.from, it.to, it.target, r, -1)); n++; m.t2++; }
            double lr = 1e-3 * Math.min(1.0, (stepOffset + st + 1) / 100.0); step(m.psU, n, lr); if (!unitsOnly) step(m.psO, n, lr); } }

    // ================================================================ sélection fonctionnelle
    /** utilité par unité candidate active : Σ (perte sans l'unité − perte avec) / |VAL|, séparément pour T1 et T2 (parenthésage équilibré, déterministe). */
    double[][] utilities(Model m, List<Item> val) { double[][] u = new double[2][m.lib.seq.size()]; for (Item it : val) { Tape.reset(); double base = m.lossOn(it.x0, it.L, it.from, it.to, it.target, null, -1).get(0, 0); Set<Integer> used = new HashSet<>(); for (int x : m.lib.parse(it.L, it.from, it.to, null, -1)) if (!m.lib.isLetter(x)) used.add(x);
            for (int x : used) { Tape.reset(); double without = m.lossOn(it.x0, it.L, it.from, it.to, it.target, null, x).get(0, 0); u[it.t2 ? 1 : 0][x] += (without - base) / val.size(); } } return u; }
    List<Item> valSet(Model m, long seed, int n) { Random r = new Random(seed); List<Item> v = new ArrayList<>(); for (int i = 0; i < n; i++) v.add(t1Item(r, 1, 4)); for (int i = 0; i < n; i++) v.add(t2Item(m, r, 1, 4)); return v; }
    /** une ronde de sélection : abandon des candidats d'utilité totale ≤ 0 ; renvoie un résumé (diagnostic : vrais mots parmi les gardés/abandonnés, influence de T2). */
    String selectRound(Model m, long seed, boolean useT2) { List<Item> val = valSet(m, seed, 200); double[][] u = utilities(m, val); int kept = 0, dropped = 0, keptTrue = 0, droppedTrue = 0, flip = 0;
        List<double[]> diag = new ArrayList<>(); for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; double tot = u[0][x] + (useT2 ? u[1][x] : 0); boolean keep = tot > 0; boolean keepT1only = u[0][x] > 0; if (keep != keepT1only) flip++;
            boolean tw = W.isTrueWordStatic(this, m.lib.seq.get(x)); diag.add(new double[] { tot, tw ? 1 : 0 }); if (keep) { kept++; if (tw) keptTrue++; } else { m.lib.abandon(x); dropped++; if (tw) droppedTrue++; } }
        return "gardes=" + kept + " (vrais_mots " + keptTrue + ") abandonnes=" + dropped + " (vrais_mots " + droppedTrue + ") decisions_changees_par_T2=" + flip + " AUC_utilite_vrais_mots=" + f3(auc(diag)) + " requetes_validation=" + val.size(); }
    final Seg05 W = this;
    boolean isTrueWordStatic(Seg05 s, int[] q) { return s.isTrueWord(q); }
    static double auc(List<double[]> d) { int pos = 0, neg = 0; double s = 0; for (double[] a : d) for (double[] b : d) if (a[1] == 1 && b[1] == 0) { s += a[0] > b[0] ? 1 : a[0] == b[0] ? 0.5 : 0; } for (double[] a : d) if (a[1] == 1) pos++; else neg++; return pos == 0 || neg == 0 ? Double.NaN : s / (pos * (double) neg); }

    // ================================================================ évaluations
    double accT1(Model m, int K, int mode, int N, long seed, boolean held) { Random r = new Random(seed), rb = new Random(seed + 1); int ok = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = held ? withHeld(r, K, K) : trainable(w.gen(r, mode, K, K)); int[] L = letters(e); int x0 = r.nextInt(6); if (m.predict(x0, L, 0, L.length, rb) == exec(x0, L, 0, L.length)) ok++; } return (double) ok / N; }
    /** fonctions des mots isolés (évaluation privilégiée : mots exacts appliqués seuls). */
    double accWords(Model m, long seed) { Random rb = new Random(seed); int ok = 0, n = 0; for (int[] t : trueWords) for (int x0 = 0; x0 < 6; x0++) { n++; if (m.predict(x0, t, 0, t.length, rb) == exec(x0, t, 0, t.length)) ok++; } return (double) ok / n; }
    /** T3 : flux de K = 3–4 mots, état de départ, but atteint par un mot du flux ; le modèle choisit parmi les fragments de 1–2 unités de son découpage celui de plus forte probabilité du but ; réussite vérifiée par exécution. Renvoie [réussite, référence hasard]. */
    double[] t3(Model m, int N, long seed) { return t3(m, N, seed, Integer.MAX_VALUE); }
    /** T3 à budget d'évaluation B : si le modèle propose plus de B fragments candidats, B sont tirés au hasard (graine fixe) ; renvoie [réussite, hasard, candidats évalués/épisode]. */
    double[] t3(Model m, int N, long seed, int B) { Random r = new Random(seed), rs = new Random(seed + 77); int ok = 0; double chance = 0, nev = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = trainable(w.gen(r, 0, 3, 4)); int[] L = letters(e); int s = r.nextInt(6); int j = r.nextInt(e.K); int goal = AbsWorld.COMP[s][w.lex.effect[e.motifs[j]]];
            List<int[]> cands = new ArrayList<>(); if (m.seq()) { for (int a = 0; a < L.length; a++) for (int b = a + 1; b <= L.length; b++) cands.add(new int[] { a, b }); } else { List<Integer> ends = new ArrayList<>(); m.lib.parse(L, 0, L.length, ends, -1); for (int a = 0; a < ends.size(); a++) for (int b = a; b < Math.min(ends.size(), a + 2); b++) cands.add(new int[] { a == 0 ? 0 : ends.get(a - 1), ends.get(b) }); }
            if (cands.size() > B) { Collections.shuffle(cands, rs); cands = new ArrayList<>(cands.subList(0, B)); } nev += cands.size();
            double best = -1; int[] arg = null; int good = 0; for (int[] c : cands) { double p = m.probOf(s, L, c[0], c[1], goal); if (p > best) { best = p; arg = c; } if (exec(s, L, c[0], c[1]) == goal) good++; } chance += (double) good / cands.size(); if (exec(s, L, arg[0], arg[1]) == goal) ok++; }
        return new double[] { (double) ok / N, chance / N, nev / N }; }
    /** frontières vs générateur (descriptif) et nombre moyen d'unités par flux (coût de composition). */
    double[] bounds(Model m, int N, long seed) { Random r = new Random(seed); int tp = 0, fp = 0, fn = 0; double units = 0, words = 0; for (int i = 0; i < N; i++) { AbsWorld.Ex e = trainable(w.gen(r, 0, 3, 3)); int[] L = letters(e); boolean[] tb = trueEnds(e); boolean[] pb = new boolean[L.length]; List<Integer> ends = new ArrayList<>(); if (m.seq()) ends.add(L.length); else m.lib.parse(L, 0, L.length, ends, -1); for (int x : ends) pb[x - 1] = true;
            for (int j = 0; j < L.length - 1; j++) { if (pb[j] && tb[j]) tp++; else if (pb[j]) fp++; else if (tb[j]) fn++; } units += ends.size(); words += e.K; } return new double[] { 2.0 * tp / Math.max(1, 2 * tp + fp + fn), units / words, units / N }; }
    /** substitution : mot remplacé par une variante de même motif (même effet) → prédiction inchangée ; par le ressemblant d'effet différent → conséquence correcte. */
    double[] substitution(Model m, int N, long seed) { Random r = new Random(seed), rb = new Random(seed + 3); int same = 0, n1 = 0, fol = 0, n2 = 0; for (int it = 0; it < 40 * N && (n1 < N || n2 < N); it++) { AbsWorld.Ex e = trainable(w.gen(r, 0, 3, 3)); int k = r.nextInt(3), mo = e.motifs[k]; int x0 = r.nextInt(6); int[] L = letters(e); int pe = m.predict(x0, L, 0, L.length, rb);
            List<Integer> vs = w.lex.variants.get(mo); if (vs.size() > 1 && n1 < N) { int cur = vs.indexOf(e.variantCode[k]); int alt = 1 - cur; if (!heldCodes.contains(vs.get(alt))) { int[] vc = new int[3]; for (int q = 0; q < 3; q++) vc[q] = w.lex.variants.get(e.motifs[q]).indexOf(e.variantCode[q]); vc[k] = alt; int[] L2 = letters(w.render(e.type, e.motifs, vc)); if (m.predict(x0, L2, 0, L2.length, rb) == pe) same++; n1++; } }
            int lk = -1; for (int[] lp : w.lex.lookalike) { if (lp[0] == mo) lk = lp[1]; if (lp[1] == mo) lk = lp[0]; } if (lk >= 0 && n2 < N) { int[] ms = e.motifs.clone(); ms[k] = lk; AbsWorld.Ex f = trainable(w.render(e.type, ms, new int[3])); int[] L3 = letters(f); if (m.predict(x0, L3, 0, L3.length, rb) == exec(x0, L3, 0, L3.length)) fol++; n2++; } }
        return new double[] { (double) same / Math.max(1, n1), (double) fol / Math.max(1, n2) }; }

    // ================================================================ nouvelles réalisations avec expérience
    /** identifiabilité symbolique : avec les conséquences des flux FEW (effets des autres mots connus), l'effet de chaque variante retenue est-il unique ? */
    String heldIdentifiability(List<AbsWorld.Ex> few, List<Integer> x0s) { StringBuilder sb = new StringBuilder(); for (int hc : heldCodes) { int ncons = 0; for (int g = 0; g < 6; g++) { boolean ok = true, seen = false; for (int i = 0; i < few.size(); i++) { AbsWorld.Ex e = few.get(i); int s = x0s.get(i); boolean has = false; for (int k = 0; k < e.K; k++) { int eff = e.variantCode[k] == hc ? g : w.lex.effect[e.motifs[k]]; if (e.variantCode[k] == hc) has = true; s = AbsWorld.COMP[s][eff]; } if (has) { seen = true; if (s != exec(x0s.get(i), letters(e), 0, letters(e).length)) ok = false; } } if (ok && seen) ncons++; } sb.append(" variante_").append(hc).append("=").append(ncons); } return sb.toString(); }
    /** phase d'expérience : nFew flux contenant des variantes retenues ; ajout d'unités (S4 : mots exacts privilégiés ; S1/S2/S3 : proposition sur FEW ; S0/SEQ : aucune), entraînement des plongements d'unités seuls ; S2/S3 : sélection sur FEW-VAL. */
    String fewShot(Model m, int nFew, int upd, long seed) { Random r = new Random(seed); List<AbsWorld.Ex> few = new ArrayList<>(); List<Integer> x0s = new ArrayList<>(); List<Item> pool = new ArrayList<>(); for (int i = 0; i < nFew; i++) { AbsWorld.Ex e = withHeld(r, 1, 3); few.add(e); Item it = new Item(); it.L = letters(e); it.x0 = r.nextInt(6); x0s.add(it.x0); it.from = 0; it.to = it.L.length; it.target = exec(it.x0, it.L, 0, it.L.length); pool.add(it); }
        String ident = heldIdentifiability(few, x0s); int added = 0;
        if (m.cond.equals("S4")) for (int[] h : heldWords) { m.lib.add(h, "privilegie"); added++; }
        else if (m.cond.equals("S1") || m.cond.equals("S2") || m.cond.equals("S3")) { List<int[]> fl = new ArrayList<>(); for (AbsWorld.Ex e : few) fl.add(letters(e)); for (int[] c : statCandidates(fl, 1000)) { if (added >= 8) break; if (m.lib.idx.containsKey(Arrays.toString(c))) continue; m.lib.add(c, "experience"); added++; } }
        int nT2 = 0; for (AbsWorld.Ex e : few) for (int q = 0; q < 3; q++) { Item it = new Item(); it.L = letters(e); int[] sp = m.span(it.L, r); it.from = sp[0]; it.to = sp[1]; it.x0 = r.nextInt(6); it.target = exec(it.x0, it.L, it.from, it.to); it.t2 = true; pool.add(it); nT2++; }
        double before = accT1(m, 2, 0, 200, 71, true); train(m, upd, r, 1000, true, pool);
        String sel = ""; if (m.cond.equals("S2") || m.cond.equals("S3")) { Random rv = new Random(seed + 9); List<Item> v = new ArrayList<>(); for (int i = 0; i < nFew; i++) { AbsWorld.Ex e = withHeld(rv, 1, 3); Item it = new Item(); it.L = letters(e); it.x0 = rv.nextInt(6); it.from = 0; it.to = it.L.length; it.target = exec(it.x0, it.L, 0, it.L.length); v.add(it); } double[][] u = utilities(m, v); int ab = 0; for (int x = 0; x < m.lib.seq.size(); x++) if (m.lib.origin.get(x).equals("experience") && m.lib.active.get(x) && u[0][x] <= 0) { m.lib.abandon(x); ab++; } sel = " abandonnees_apres_validation=" + ab; }
        boolean heldInLib = true; for (int[] h : heldWords) { Integer u = m.lib.idx.get(Arrays.toString(h)); if (u == null || !m.lib.active.get(u)) heldInLib = false; }
        return "NOUVELLES_REALISATIONS identifiabilite(effets coherents par variante retenue):" + ident + " | unites_ajoutees=" + added + sel + " variantes_retenues_dans_bibliotheque=" + heldInLib + " flux_experience=" + nFew + " experiences_T2=" + nT2 + " | K2 avant=" + f3(before) + " apres=" + f3(accT1(m, 2, 0, 200, 71, true)) + " K3 apres=" + f3(accT1(m, 3, 0, 200, 72, true)); }

    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    // ================================================================ exécution
    public static void main(String[] a) { String cond = a[0]; long init = Long.parseLong(a[1]); long lex = Long.parseLong(a[2]); int upd = Integer.parseInt(a[3]); int N = a.length > 4 ? Integer.parseInt(a[4]) : 60;
        Seg05 W = new Seg05(lex); Model m = new Model(W, cond, init); long t0 = System.currentTimeMillis();
        Random rp = new Random(lex * 1000 + 1); List<int[]> prop = new ArrayList<>(); for (int i = 0; i < 2000; i++) prop.add(letters(W.trainable(W.w.gen(rp, 0, 1, 4))));
        List<int[]> stat = statCandidates(prop, N); StringBuilder cov = new StringBuilder("COUVERTURE_PROPOSITION (rappel des " + W.trueWords.size() + " mots d'entrainement)"); for (int n : new int[] { 15, 30, 60, 120, 240 }) cov.append(" N").append(n).append("=").append(f3(W.recall(statCandidates(prop, n))));
        List<int[]> rand = randCandidates(prop, stat, new Random(lex * 1000 + init + 2)); cov.append(" | aleatoires N").append(N).append("=").append(f3(W.recall(rand)));
        switch (cond) { case "S1": case "S2": for (int[] c : stat) m.lib.add(c, "statistique"); break; case "S3": for (int[] c : rand) m.lib.add(c, "aleatoire"); break; case "S4": for (int[] t : W.trueWords) m.lib.add(t, "privilegie"); break;
            case "W2": { for (int[] t : W.trueWords) m.lib.add(t, "privilegie"); Random rw = new Random(lex + 77); Map<String, int[]> pairs = new LinkedHashMap<>(); for (int i = 0; i < 2000; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(rw, 0, 2, 4)); for (int k = 0; k + 1 < e.K; k++) { int[] p1 = W.w.lex.code.get(e.variantCode[k]), p2 = W.w.lex.code.get(e.variantCode[k + 1]); int[] pr = new int[p1.length + p2.length]; System.arraycopy(p1, 0, pr, 0, p1.length); System.arraycopy(p2, 0, pr, p1.length, p2.length); pairs.putIfAbsent(Arrays.toString(pr), pr); } } int n = 0; for (int[] pr : pairs.values()) { if (n++ >= 400) break; m.lib.add(pr, "paire"); } break; }
            case "S0": case "SEQ": break; default: throw new IllegalArgumentException(cond); }
        int libSize0 = m.lib.activeCandidates(); double libTrue0 = 0; for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && W.isTrueWord(m.lib.seq.get(x))) libTrue0++;
        System.out.println("SEG05 cond=" + cond + " init=" + init + " monde(lex)=" + lex + " upd=" + upd + " N=" + N + " candidats_initiaux=" + libSize0 + " dont_vrais_mots=" + (int) libTrue0 + " params_operateur=" + m.psO.count()); System.out.println(cov);
        Random r = new Random(init * 104729L + lex); boolean select = cond.equals("S2") || cond.equals("S3"); int rounds = 3, per = upd / rounds;
        for (int k = 0; k < rounds; k++) { W.train(m, per, r, k * per, false, null); if (select && k < rounds - 1) System.out.println("SELECTION ronde=" + (k + 1) + " " + W.selectRound(m, lex * 10 + k, true) + " candidats_actifs=" + m.lib.activeCandidates()); }
        if (!select && !cond.equals("S0") && !cond.equals("SEQ")) { // diagnostic du signal (sans abandon) : utilité des unités pour la bibliothèque non sélectionnée
            List<Item> val = W.valSet(m, lex * 10 + 9, 200); double[][] u = W.utilities(m, val); List<double[]> d1 = new ArrayList<>(), d2 = new ArrayList<>(), d12 = new ArrayList<>(); for (int x = 0; x < m.lib.seq.size(); x++) { if (m.lib.isLetter(x) || !m.lib.active.get(x)) continue; double tw = W.isTrueWord(m.lib.seq.get(x)) ? 1 : 0; d1.add(new double[] { u[0][x], tw }); d2.add(new double[] { u[1][x], tw }); d12.add(new double[] { u[0][x] + u[1][x], tw }); }
            System.out.println("SIGNAL_UTILITE (sans abandon) AUC_vrais_mots T1=" + f3(auc(d1)) + " T2=" + f3(auc(d2)) + " T1+T2=" + f3(auc(d12))); }
        long tr = (System.currentTimeMillis() - t0) / 1000; int act = m.lib.activeCandidates(), actTrue = 0; for (int x = 0; x < m.lib.seq.size(); x++) if (!m.lib.isLetter(x) && m.lib.active.get(x) && W.isTrueWord(m.lib.seq.get(x))) actTrue++;
        System.out.println("BIBLIOTHEQUE candidats_actifs=" + act + " vrais_mots_actifs=" + actTrue + "/" + W.trueWords.size());
        System.out.println("COUTS secs_entrainement=" + tr + " exemples_T1=" + m.t1 + " experiences_T2=" + m.t2 + " requetes_env=" + m.envQueries + " compositions=" + m.compose);
        StringBuilder sb = new StringBuilder("ACC_T1"); for (int K : new int[] { 1, 2, 3, 4 }) sb.append(" K").append(K).append("=").append(f3(W.accT1(m, K, 0, 200, 1000 + K, false))); sb.append(" K6=").append(f3(W.accT1(m, 6, 2, 200, 1006, false))).append(" K8=").append(f3(W.accT1(m, 8, 2, 200, 1008, false))).append(" inedites_K3=").append(f3(W.accT1(m, 3, 1, 200, 1031, false))); System.out.println(sb);
        double[] t3 = W.t3(m, 200, 1041); double[] t3b = W.t3(m, 200, 1041, 8); System.out.println("T3_BUDGET8 reussite=" + f3(t3b[0]) + " hasard=" + f3(t3b[1]) + " candidats_evalues/episode=" + f3(t3b[2]) + " | sans_budget candidats_evalues/episode=" + f3(t3[2]));
        System.out.println("T3_SELECTION_BUT (transfert, non entraine) reussite=" + f3(t3[0]) + " hasard=" + f3(t3[1]) + " | MOTS_ISOLES (eval. privilegiee)=" + f3(W.accWords(m, 1051)));
        double[] b = W.bounds(m, 200, 1061); System.out.println("DECOUPAGE F1_frontieres=" + f3(b[0]) + " unites/mots=" + f3(b[1]) + " compositions/flux(K3)=" + f3(b[2]));
        double[] su = W.substitution(m, 200, 1071); System.out.println("SUBSTITUTION meme_effet_inchange=" + f3(su[0]) + " ressemblant_effet_different_correct=" + f3(su[1]));
        System.out.println(W.fewShot(m, 20, 200, lex * 10 + 5));
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
