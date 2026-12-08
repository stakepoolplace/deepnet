package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ACQ-01 neuronal (implémentation technique ; constituants FOURNIS = contrôle diagnostique).
 * Domaine : S4 engendré par 3 transpositions adjacentes (s0, s1, s2) : 21 des 24 éléments ne sont réalisés par aucune primitive → une composition acquise est un élément NOUVEAU
 * (revue stratégique P2). Opérateur : Compose(a,b) = lnc(Mlp(2D,128,D)), réduction équilibrée (TREE : composés dans les deux emplacements ; revue P1). Sortie : 24 classes.
 * Cycle : (1) unités primitives fournies ; (2) apprentissage de la composition ; (3) validation fonctionnelle d'une macro (définition = mot de primitives) par des requêtes à
 * l'environnement sur des contextes NOUVEAUX ; (4) représentation réutilisable ; (5) mémoire ; (6) réutilisation dans de nouvelles compositions, y compris une macro de macros.
 * Conditions de mémoire : T temporaire (réexpansion de la définition à chaque usage) ; R résultats mémorisés (table contexte → issue des requêtes de validation : une issue
 * particulière, pas une compétence) ; M composition mémorisée (vecteur z de la macro, compilé depuis la définition) ; P représentation paramétrique (nouvelle ligne
 * d'embedding apprise par gradient depuis les SEULES issues observées, opérateur gelé) ; H (évaluation) macro de niveau 2 définie sur des macros.
 * Coûts comptés : compositions, requêtes à l'environnement, pas de gradient, réels stockés, consultations.
 */
public final class AcqNet {
    static final int D = AbsNet.D, NG = 3, NE = 24, MAXMAC = 16;
    static final int[][] EL = new int[NE][]; static final int[][] MUL = new int[NE][NE]; static final int[] GEN = new int[NG]; static int ID;
    static { List<int[]> ps = new ArrayList<>(); perm(new int[] { 0, 1, 2, 3 }, 0, ps); ps.sort((x, y) -> Arrays.toString(x).compareTo(Arrays.toString(y))); for (int i = 0; i < NE; i++) EL[i] = ps.get(i);
        for (int a = 0; a < NE; a++) for (int b = 0; b < NE; b++) { int[] r = new int[4]; for (int x = 0; x < 4; x++) r[x] = EL[b][EL[a][x]]; MUL[a][b] = idx(r); }
        for (int g = 0; g < NG; g++) { int[] t = { 0, 1, 2, 3 }; t[g] = g + 1; t[g + 1] = g; GEN[g] = idx(t); } ID = idx(new int[] { 0, 1, 2, 3 }); }
    static void perm(int[] a, int k, List<int[]> out) { if (k == a.length) { out.add(a.clone()); return; } for (int i = k; i < a.length; i++) { int t = a[k]; a[k] = a[i]; a[i] = t; perm(a, k + 1, out); t = a[k]; a[k] = a[i]; a[i] = t; } }
    static int idx(int[] p) { for (int i = 0; i < NE; i++) if (Arrays.equals(EL[i], p)) return i; throw new IllegalStateException(); }
    static int prodOfGens(int[] w) { int s = ID; for (int g : w) s = MUL[s][GEN[g]]; return s; }

    /** Unité : primitive (g ≥ 0) ou macro (id dans la bibliothèque). */
    static final class Unit { final int gen, mac; Unit(int gen, int mac) { this.gen = gen; this.mac = mac; } static Unit g(int g) { return new Unit(g, -1); } static Unit m(int m) { return new Unit(-1, m); } }
    /** Macro : définition = liste d'unités (primitives, ou macros pour le niveau 2). */
    static final class Macro { List<Unit> def; int elem; double[] z; boolean valid; Map<Integer, Integer> results = new HashMap<>(); int level; }

    static final class Cost { long compose, queries, gradSteps, stored, lookups; String s() { return "compositions=" + compose + " requetes=" + queries + " pas_gradient=" + gradSteps + " reels_stockes=" + stored + " consultations=" + lookups; } }

    final ParamStore ps = new ParamStore(), psMac = new ParamStore(); final Embedding prim, mac; final Mlp cmp; final Linear out; final boolean exact; final List<Macro> lib = new ArrayList<>(); final Cost cost = new Cost();
    AcqNet(long seed, boolean exact) { Random r = new Random(seed * 131 + 7); prim = new Embedding(ps, "prim", NG, D, r); cmp = new Mlp(ps, "cmp", 2 * D, 128, D, r); out = new Linear(ps, "out", D, NE, r); mac = new Embedding(psMac, "mac", MAXMAC, D, r); this.exact = exact; }
    static Mat lnc(Mat x) { return AbsNet.lnc(x); }
    /** mode exact (ORACLE pour les tests de la chaîne) : la « représentation » est l'élément lui-même, encodé dans un vecteur de 24 composantes ; composition = table. */
    Mat compose(Mat a, Mat b) { cost.compose++; if (exact) { int x = argmax(a), y = argmax(b); return onehot(MUL[x][y]); } return lnc(cmp.forward(Ops.concatCols(Arrays.asList(a, b)))); }
    Mat onehot(int e) { double[][] v = new double[1][D]; v[0][e] = 1; return Ops.constant(v); }
    Mat leafPrim(int g) { return exact ? onehot(GEN[g]) : lnc(prim.lookup(g)); }
    int classify(Mat z) { return exact ? argmax(z) : argmax(out.forward(z)); }
    static int argmax(Mat m) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(0, j) > m.get(0, b)) b = j; return b; }
    Mat reduce(List<Mat> xs) { List<Mat> cur = new ArrayList<>(xs); while (cur.size() > 1) { List<Mat> nx = new ArrayList<>(); for (int i = 0; i < cur.size(); i += 2) nx.add(i + 1 < cur.size() ? compose(cur.get(i), cur.get(i + 1)) : cur.get(i)); cur = nx; } return cur.get(0); }
    /** parenthésage aléatoire (toutes formes d'arbre binaire) : exige un opérateur clos quelle que soit la forme. */
    Mat foldRandom(int[] w, int lo, int hi, Random r) { if (hi - lo == 1) return leafPrim(w[lo]); int cut = lo + 1 + r.nextInt(hi - lo - 1); return compose(foldRandom(w, lo, cut, r), foldRandom(w, cut, hi, r)); }
    boolean randShapes = false;
    Mat foldWord(int[] w) { List<Mat> xs = new ArrayList<>(); for (int g : w) xs.add(leafPrim(g)); return reduce(xs); }

    // ---------------------------------------------------------------- (2) apprentissage de la composition (primitives fournies)
    void trainOperator(long seed, int updates, int lmax, int batch) { if (exact) return; Random r = new Random(seed * 7 + 3);
        for (int st = 0; st < updates; st++) { ps.zeroGrad(); for (int b = 0; b < batch; b++) { int L = 1 + r.nextInt(lmax); int[] w = new int[L]; for (int i = 0; i < L; i++) w[i] = r.nextInt(NG); Tape.reset(); Tape.backward(Ops.crossEntropyRows(out.forward(randShapes ? foldRandom(w, 0, w.length, r) : foldWord(w)), new int[] { prodOfGens(w) })); }
            ps.scaleGrad(1.0 / batch); ps.clipGlobalNorm(1.0); ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0)); } cost.compose = 0; }
    double accLen(int L, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] w = new int[L]; for (int k = 0; k < L; k++) w[k] = r.nextInt(NG); Tape.reset(); if (classify(foldWord(w)) == prodOfGens(w)) ok++; } return (double) ok / N; }
    /** injection : z(composé) utilisé comme unité (2e argument) — préalable à toute bibliothèque (revue P1). */
    double injection(int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] a = word(r, 1 + r.nextInt(3)), b = word(r, 2 + r.nextInt(3)); Tape.reset(); Mat z = compose(foldWord(a), foldWord(b).detach()); if (classify(z) == MUL[prodOfGens(a)][prodOfGens(b)]) ok++; } return (double) ok / N; }
    static int[] word(Random r, int L) { int[] w = new int[L]; for (int i = 0; i < L; i++) w[i] = r.nextInt(NG); return w; }

    // ---------------------------------------------------------------- (3)–(5) acquisition d'une macro
    int elemOf(List<Unit> def) { int s = ID; for (Unit u : def) s = MUL[s][u.gen >= 0 ? GEN[u.gen] : lib.get(u.mac).elem]; return s; }
    /** représentation d'une unité selon la condition. */
    Mat unitRep(Unit u, char cond) { if (u.gen >= 0) return leafPrim(u.gen); Macro m = lib.get(u.mac); cost.lookups++;
        switch (cond) { case 'T': { List<Mat> xs = new ArrayList<>(); for (Unit v : m.def) xs.add(unitRep(v, 'T')); return reduce(xs); }
            case 'M': return Ops.constant(new double[][] { m.z.clone() });
            case 'P': return exact ? onehot(m.elem) : lnc(mac.lookup(u.mac));
            case 'S': return onehot(m.elem);
            default: throw new IllegalStateException("" + cond); } }
    /** Acquiert une macro : validation sur nTest contextes nouveaux (requêtes à l'environnement) ; construit la représentation selon cond. Retourne vrai si validée. */
    boolean acquire(List<Unit> def, char cond, int nTest, double theta, Random r, int pSteps) { Macro m = new Macro(); m.def = def; m.elem = elemOf(def); int id = lib.size(); lib.add(m); m.level = def.stream().anyMatch(u -> u.mac >= 0) ? 2 : 1;
        // représentation candidate compilée depuis la définition (T et M), ou apprise depuis les issues (P)
        if (cond == 'M' || cond == 'T') { Tape.reset(); List<Mat> xs = new ArrayList<>(); for (Unit u : def) xs.add(unitRep(u, cond == 'M' ? 'M' : 'T')); Mat z = reduce(xs); m.z = new double[z.c]; for (int k = 0; k < z.c; k++) m.z[k] = z.get(0, k); }
        // requêtes : contexte x (mot de 1–3 primitives) puis la macro ; l'environnement renvoie l'issue x∘m
        int[][] ctx = new int[nTest][]; int[] outc = new int[nTest]; for (int i = 0; i < nTest; i++) { ctx[i] = word(r, 1 + r.nextInt(3)); outc[i] = MUL[prodOfGens(ctx[i])][m.elem]; cost.queries++; m.results.put(prodOfGens(ctx[i]), outc[i]); }
        if (cond == 'P' && !exact) { for (int st = 0; st < pSteps; st++) { psMac.zeroGrad(); for (int i = 0; i < nTest; i++) { Tape.reset(); Mat z = compose(foldWord(ctx[i]).detach(), lnc(mac.lookup(id))); Tape.backward(Ops.crossEntropyRows(out.forward(z), new int[] { outc[i] })); } psMac.scaleGrad(1.0 / nTest); psMac.adamStep(1e-2); cost.gradSteps++; } }
        if (cond == 'R') { m.valid = true; cost.stored += 2L * nTest; return true; }
        int ok = 0; for (int i = 0; i < nTest; i++) { Tape.reset(); if (classify(compose(foldWord(ctx[i]), unitRep(Unit.m(id), cond))) == outc[i]) ok++; } m.valid = ok >= theta * nTest;
        cost.stored += cond == 'M' ? D : cond == 'P' ? D : (long) def.size(); return m.valid; }

    // ---------------------------------------------------------------- (6) réutilisation
    /** Exactitude sur des compositions nouvelles : contexte neuf (mot de 1–3 primitives) suivi de n unités (macros validées et primitives). R : table de résultats seulement. */
    double reuse(char cond, List<Integer> macs, int N, long seed, int nUnits) { Random r = new Random(seed); int ok = 0;
        for (int i = 0; i < N; i++) { int[] c = word(r, 1 + r.nextInt(3)); List<Unit> us = new ArrayList<>(); for (int k = 0; k < nUnits; k++) us.add(k == 0 || r.nextBoolean() ? Unit.m(macs.get(r.nextInt(macs.size()))) : Unit.g(r.nextInt(NG))); int tgt = prodOfGens(c); for (Unit u : us) tgt = MUL[tgt][u.gen >= 0 ? GEN[u.gen] : lib.get(u.mac).elem];
            if (cond == 'R') { int s = prodOfGens(c); boolean known = true; for (Unit u : us) { if (u.gen >= 0) s = MUL[s][GEN[u.gen]]; else { Integer o = lib.get(u.mac).results.get(s); cost.lookups++; if (o == null) { known = false; break; } s = o; } } if ((known ? s : r.nextInt(NE)) == tgt) ok++; continue; }
            Tape.reset(); List<Mat> xs = new ArrayList<>(); xs.add(foldWord(c)); for (Unit u : us) xs.add(unitRep(u, cond)); if (classify(reduce(xs)) == tgt) ok++; }
        return (double) ok / N; }

    // ---------------------------------------------------------------- campagne technique
    static List<Unit> randomDef(Random r, int L, Set<Integer> avoid) { while (true) { List<Unit> d = new ArrayList<>(); int[] w = word(r, L); for (int g : w) d.add(Unit.g(g)); int e = prodOfGens(w); boolean prim = e == ID; for (int g : GEN) if (g == e) prim = true; if (!prim && !avoid.contains(e)) { avoid.add(e); return d; } } }
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }


    // ================================================================ réplication (mondes indépendants, éléments retenus, référence symbolique, amortissement)
    static Set<Integer> HELD = new HashSet<>();
    /** monde : 3 générateurs tirés au hasard (engendrant S4) ; monde 0 = transpositions adjacentes (instrument initial). */
    static void setWorld(long world) { if (world == 0) return; Random r = new Random(world * 7919 + 1); while (true) { for (int g = 0; g < NG; g++) { int e; do e = r.nextInt(NE); while (e == ID); GEN[g] = e; } Set<Integer> cl = new HashSet<>(); cl.add(ID); boolean grow = true; while (grow) { grow = false; for (int x : new ArrayList<>(cl)) for (int g : GEN) if (cl.add(MUL[x][g])) grow = true; } if (cl.size() == NE && GEN[0] != GEN[1] && GEN[1] != GEN[2] && GEN[0] != GEN[2]) return; } }
    static void setHeld(long world, int k) { HELD.clear(); Random r = new Random(world * 31 + 5); List<Integer> c = new ArrayList<>(); for (int e = 0; e < NE; e++) { boolean g = e == ID; for (int x : GEN) if (x == e) g = true; if (!g) c.add(e); } Collections.shuffle(c, r); for (int i = 0; i < k; i++) HELD.add(c.get(i)); }
    void trainOperatorHeld(long seed, int updates, int lmax, int batch) { Random r = new Random(seed * 7 + 3); for (int st = 0; st < updates; st++) { ps.zeroGrad(); for (int b = 0; b < batch; b++) { int[] w; do { w = word(r, 1 + r.nextInt(lmax)); } while (HELD.contains(prodOfGens(w))); Tape.reset(); Tape.backward(Ops.crossEntropyRows(out.forward(foldRandom(w, 0, w.length, r)), new int[] { prodOfGens(w) })); } ps.scaleGrad(1.0 / batch); ps.clipGlobalNorm(1.0); ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0)); } cost.compose = 0; }
    /** acquisition avec contextes de validation dont l'issue est observable par la tête (issue ∉ HELD). */
    boolean acquireH(List<Unit> def, char cond, int nTest, double theta, Random r, int pSteps) { Macro m = new Macro(); m.def = def; m.elem = elemOf(def); int id = lib.size(); lib.add(m);
        if (cond == 'M' || cond == 'T') { Tape.reset(); List<Mat> xs = new ArrayList<>(); for (Unit u : def) xs.add(unitRep(u, cond)); Mat z = reduce(xs); m.z = new double[z.c]; for (int k = 0; k < z.c; k++) m.z[k] = z.get(0, k); }
        int[][] ctx = new int[nTest][]; int[] outc = new int[nTest]; for (int i = 0; i < nTest; i++) { do { ctx[i] = word(r, 1 + r.nextInt(3)); outc[i] = MUL[prodOfGens(ctx[i])][m.elem]; } while (HELD.contains(outc[i]) || HELD.contains(prodOfGens(ctx[i]))); cost.queries++; m.results.put(prodOfGens(ctx[i]), outc[i]); }
        if (cond == 'P') { for (int st = 0; st < pSteps; st++) { psMac.zeroGrad(); for (int i = 0; i < nTest; i++) { Tape.reset(); Tape.backward(Ops.crossEntropyRows(out.forward(compose(foldWord(ctx[i]).detach(), lnc(mac.lookup(id)))), new int[] { outc[i] })); } psMac.scaleGrad(1.0 / nTest); psMac.adamStep(1e-2); cost.gradSteps++; } }
        if (cond == 'R') { m.valid = true; cost.stored += 2L * nTest; return true; }
        if (cond == 'S') { m.valid = true; cost.stored += 1; return true; } // référence symbolique compacte : la transformation complète (l'élément) est stockée
        int ok = 0; for (int i = 0; i < nTest; i++) { Tape.reset(); if (classify(compose(foldWord(ctx[i]), unitRep(Unit.m(id), cond))) == outc[i]) ok++; } m.valid = ok >= theta * nTest; cost.stored += cond == 'T' ? def.size() : D; return m.valid; }
    /** réutilisation : contexte neuf puis n unités ; cibles ∉ HELD ; sel = macros utilisables. Retourne exactitude ; S symbolique. */
    double reuseH(char cond, List<Integer> macs, int N, long seed, int nUnits) { Random r = new Random(seed); int ok = 0, n = 0;
        while (n < N) { int[] c = word(r, 1 + r.nextInt(3)); List<Unit> us = new ArrayList<>(); for (int k = 0; k < nUnits; k++) us.add(k == 0 || r.nextBoolean() ? Unit.m(macs.get(r.nextInt(macs.size()))) : Unit.g(r.nextInt(NG))); int tgt = prodOfGens(c); for (Unit u : us) tgt = MUL[tgt][u.gen >= 0 ? GEN[u.gen] : lib.get(u.mac).elem]; if (HELD.contains(tgt) || HELD.contains(prodOfGens(c))) continue; n++;
            if (cond == 'S') { int s = prodOfGens(c); for (Unit u : us) { s = MUL[s][u.gen >= 0 ? GEN[u.gen] : lib.get(u.mac).elem]; cost.lookups++; } if (s == tgt) ok++; continue; }
            if (cond == 'R') { int s = prodOfGens(c); boolean known = true; for (Unit u : us) { if (u.gen >= 0) s = MUL[s][GEN[u.gen]]; else { Integer o = lib.get(u.mac).results.get(s); cost.lookups++; if (o == null) { known = false; break; } s = o; } } if ((known ? s : r.nextInt(NE)) == tgt) ok++; continue; }
            Tape.reset(); List<Mat> xs = new ArrayList<>(); xs.add(foldWord(c)); for (Unit u : us) xs.add(unitRep(u, cond)); if (classify(reduce(xs)) == tgt) ok++; }
        return (double) ok / N; }

    static void rep(long init, long world, int upd, int hold) { setWorld(world); setHeld(world, hold); long t0 = System.currentTimeMillis(); AcqNet base = new AcqNet(init, false); base.randShapes = true; base.trainOperatorHeld(init, upd, 6, 32);
        System.out.println("REP init=" + init + " monde=" + world + " generateurs=" + Arrays.toString(GEN) + " retenus=" + HELD + " upd=" + upd + " secs=" + (System.currentTimeMillis() - t0) / 1000);
        StringBuilder sb = new StringBuilder("ACC_L"); for (int L : new int[] { 2, 4, 6, 8, 12 }) { Random r = new Random(100 + L); int ok = 0, n = 0; while (n < 300) { int[] w = word(r, L); if (HELD.contains(prodOfGens(w))) continue; n++; Tape.reset(); if (base.classify(base.foldWord(w)) == prodOfGens(w)) ok++; } sb.append(" L").append(L).append("=").append(f3(ok / 300.0)); } System.out.println(sb + " INJECTION_UNITE=" + f3(base.injection(300, 7)));
        List<double[]> snap = new ArrayList<>(); for (Param p : base.ps.all()) snap.add(p.v.clone());
        for (char cond : new char[] { 'S', 'T', 'R', 'M', 'P' }) { AcqNet m = new AcqNet(init, false); for (int i = 0; i < snap.size(); i++) System.arraycopy(snap.get(i), 0, m.ps.all().get(i).v, 0, snap.get(i).length);
            Random r = new Random(world * 1000 + 1); Set<Integer> used = new HashSet<>(); List<Integer> lv1 = new ArrayList<>(), lv1H = new ArrayList<>(), lv1K = new ArrayList<>(); int nH = 0, vH = 0;
            // 6 macros niveau 1 : 3 dont l'élément est RETENU (jamais produit à l'entraînement de l'opérateur) si hold > 0
            for (int k = 0; k < 6; k++) { List<Unit> d; boolean wantH = hold > 0 && k < 3; while (true) { Set<Integer> av = new HashSet<>(used); d = randomDef(r, 3 + r.nextInt(2), av); int e = new AcqNet(0, true).elemOfStatic(d); if (HELD.contains(e) == wantH) { used.add(e); break; } }
                boolean v = m.acquireH(d, cond, 20, 0.9, r, 150); int id = m.lib.size() - 1; if (wantH) { nH++; if (v) vH++; } if (v) { lv1.add(id); (wantH ? lv1H : lv1K).add(id); } }
            Cost acq = new Cost(); acq.compose = m.cost.compose; acq.queries = m.cost.queries; acq.gradSteps = m.cost.gradSteps; acq.stored = m.cost.stored;
            List<Integer> lv2 = new ArrayList<>(); if (lv1.size() >= 2) for (int k = 0; k < 3; k++) { List<Unit> d = new ArrayList<>(); d.add(Unit.m(lv1.get(r.nextInt(lv1.size())))); d.add(Unit.m(lv1.get(r.nextInt(lv1.size())))); d.add(Unit.g(r.nextInt(NG))); if (m.acquireH(d, cond, 20, 0.9, r, 150)) lv2.add(m.lib.size() - 1); }
            long c0 = m.cost.compose, l0 = m.cost.lookups; double r2 = lv1.isEmpty() ? Double.NaN : m.reuseH(cond, lv1, 300, 900, 2), r4 = lv1.isEmpty() ? Double.NaN : m.reuseH(cond, lv1, 300, 901, 4); double use = (m.cost.compose - c0) / 600.0, look = (m.cost.lookups - l0) / 600.0;
            double rH = lv1H.isEmpty() ? Double.NaN : m.reuseH(cond, lv1H, 300, 903, 2), rK = lv1K.isEmpty() ? Double.NaN : m.reuseH(cond, lv1K, 300, 904, 2), rL2 = lv2.isEmpty() ? Double.NaN : m.reuseH(cond, lv2, 300, 902, 2);
            System.out.println("COND " + cond + " valides_niv1=" + lv1.size() + "/6 dont_elements_retenus=" + vH + "/" + nH + " niv2=" + lv2.size() + "/3 | reut2=" + f3(r2) + " reut4=" + f3(r4) + " reut_retenus=" + f3(rH) + " reut_connus=" + f3(rK) + " reut_niv2=" + f3(rL2)
                + " | ACQ compositions=" + acq.compose + " requetes=" + acq.queries + " pas_gradient=" + acq.gradSteps + " stockes=" + acq.stored + " | USAGE compositions/item=" + f3(use) + " consultations/item=" + f3(look)); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
    int elemOfStatic(List<Unit> def) { int s = ID; for (Unit u : def) s = MUL[s][GEN[u.gen]]; return s; }

    public static void main(String[] a) { if (a[0].equals("rep")) { rep(Long.parseLong(a[1]), Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4])); return; } long seed = Long.parseLong(a[0]); int upd = Integer.parseInt(a[1]); boolean exact = a.length > 2 && a[2].equals("exact"); boolean rs = a.length > 3 && a[3].equals("rand"); long t0 = System.currentTimeMillis();
        AcqNet base = new AcqNet(seed, exact); base.randShapes = rs; base.trainOperator(seed, upd, 6, 32); System.out.println("OPERATEUR upd=" + upd + " exact=" + exact + " formes_aleatoires=" + rs + " secs=" + (System.currentTimeMillis() - t0) / 1000);
        StringBuilder sb = new StringBuilder("ACC_L"); for (int L : new int[] { 1, 2, 3, 4, 6, 8, 12 }) sb.append(" L").append(L).append("=").append(f3(base.accLen(L, 300, 100 + L))); System.out.println(sb + "   (entraînement L ≤ 6)");
        System.out.println("INJECTION_UNITE=" + f3(base.injection(300, 7)));
        List<double[]> snap = new ArrayList<>(); for (Param p : base.ps.all()) snap.add(p.v.clone());
        for (char cond : new char[] { 'T', 'R', 'M', 'P' }) { AcqNet m = new AcqNet(seed, exact); for (int i = 0; i < snap.size(); i++) System.arraycopy(snap.get(i), 0, m.ps.all().get(i).v, 0, snap.get(i).length);
            Random r = new Random(seed * 1000 + 1); Set<Integer> used = new HashSet<>(); List<Integer> lv1 = new ArrayList<>(); int validated = 0;
            for (int k = 0; k < 6; k++) { boolean v = m.acquire(randomDef(r, 3 + r.nextInt(2), used), cond, 20, 0.9, r, 150); if (v) { lv1.add(m.lib.size() - 1); validated++; } }
            Cost acq = new Cost(); acq.compose = m.cost.compose; acq.queries = m.cost.queries; acq.gradSteps = m.cost.gradSteps; acq.stored = m.cost.stored; acq.lookups = m.cost.lookups;
            // niveau 2 : macros définies sur des macros validées (pour P : apprise depuis les issues seulement)
            List<Integer> lv2 = new ArrayList<>(); int v2 = 0; if (lv1.size() >= 2 && cond != 'R') for (int k = 0; k < 3; k++) { List<Unit> d = new ArrayList<>(); d.add(Unit.m(lv1.get(r.nextInt(lv1.size())))); d.add(Unit.m(lv1.get(r.nextInt(lv1.size())))); d.add(Unit.g(r.nextInt(NG))); if (m.acquire(d, cond, 20, 0.9, r, 150)) { lv2.add(m.lib.size() - 1); v2++; } }
            if (cond == 'R') for (int k = 0; k < 3; k++) { List<Unit> d = new ArrayList<>(); d.add(Unit.m(lv1.get(r.nextInt(lv1.size())))); d.add(Unit.m(lv1.get(r.nextInt(lv1.size())))); d.add(Unit.g(r.nextInt(NG))); m.acquire(d, cond, 20, 0.9, r, 0); lv2.add(m.lib.size() - 1); }
            long c0 = m.cost.compose, l0 = m.cost.lookups; double r1 = lv1.isEmpty() ? Double.NaN : m.reuse(cond, lv1, 300, 900, 2), r3 = lv1.isEmpty() ? Double.NaN : m.reuse(cond, lv1, 300, 901, 4); long useCompose = m.cost.compose - c0, useLook = m.cost.lookups - l0;
            double rh = lv2.isEmpty() ? Double.NaN : m.reuse(cond, lv2, 300, 902, 2);
            System.out.println("COND " + cond + " macros_validees_niv1=" + validated + "/6 niv2=" + (cond == 'R' ? "n/a" : v2 + "/3") + " | reutilisation(2 unites)=" + f3(r1) + " (4 unites)=" + f3(r3) + " niveau2=" + f3(rh)
                + " | ACQUISITION " + acq.s() + " | USAGE compositions/item=" + f3(useCompose / 600.0) + " consultations/item=" + f3(useLook / 600.0) + " | STOCKAGE reels=" + m.cost.stored); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
