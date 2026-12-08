package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — ACQ-EXT : extension réelle de l'ensemble des transformations accessibles (PREREGISTRATION_V21_ACQEXT.md).
 * Monde : 4 objets (points 0–3). Deux générateurs a, b n'agissent que sur 3 points T (le 4e, f, reste fixe) et engendrent Sym(T) ≅ S3 (6 éléments) ; tout mot sur {a, b},
 * y compris tout sous-arbre intermédiaire, reste dans ce sous-groupe (fermeture) : les 18 autres transformations ne sont JAMAIS produites, même comme intermédiaires.
 * Un troisième générateur c (déplace f) est introduit à l'acquisition ; ⟨a, b, c⟩ = S4 (24 éléments, vérifié).
 * Observation = disposition finale des 4 objets (lecture structurée : 4 têtes × 4 valeurs ; une prédiction est juste si les 4 images sont justes).
 * Opérateur TREE (lnc(Mlp(2D,128,D))) entraîné sur parenthésages aléatoires (référence TREE-01).
 * Conditions d'acquisition : A0 opérateur et lecture gelés, plongement de c seul ; A0r A0 + lecture ; A1 tout, observations d'acquisition seules ; A2 A1 + rejeu d'un tampon de
 * 512 anciennes expériences ; A3 réentraînement complet depuis zéro (anciennes + nouvelles) ; A4 référence symbolique (c induit par cohérence avec les observations, table) ;
 * A5 oracle diagnostique : opérateur et lecture gelés, plongement de c optimisé avec une supervision exhaustive privilégiée (mots quelconques sur {a, b, c}).
 */
public final class AcqExt {
    static final int D = AbsNet.D, NP = 4, NE = 24;
    static final int[][] PERM = new int[NE][]; static final Map<String, Integer> IDX = new HashMap<>(); static final int[][] MUL = new int[NE][NE]; static int ID;
    static { int k = 0; int[] p = { 0, 1, 2, 3 }; List<int[]> all = new ArrayList<>(); permute(p, 0, all); for (int[] q : all) { PERM[k] = q; IDX.put(Arrays.toString(q), k); k++; } ID = IDX.get("[0, 1, 2, 3]");
        for (int x = 0; x < NE; x++) for (int y = 0; y < NE; y++) { int[] z = new int[NP]; for (int i = 0; i < NP; i++) z[i] = PERM[y][PERM[x][i]]; MUL[x][y] = IDX.get(Arrays.toString(z)); } }
    static void permute(int[] a, int i, List<int[]> out) { if (i == a.length) { out.add(a.clone()); return; } for (int j = i; j < a.length; j++) { int t = a[i]; a[i] = a[j]; a[j] = t; permute(a, i + 1, out); t = a[i]; a[i] = a[j]; a[j] = t; } }
    static Set<Integer> closure(int... gens) { Set<Integer> cl = new HashSet<>(); cl.add(ID); boolean grow = true; while (grow) { grow = false; for (int x : new ArrayList<>(cl)) for (int g : gens) if (cl.add(MUL[x][g])) grow = true; } return cl; }

    // ---------------------------------------------------------------- monde
    final int[] G = new int[3]; final int fixed; final Set<Integer> old;
    AcqExt(long world) { Random r = new Random(world * 7919 + 101); fixed = r.nextInt(NP);
        while (true) { int a = r.nextInt(NE), b = r.nextInt(NE), c = r.nextInt(NE); if (PERM[a][fixed] != fixed || PERM[b][fixed] != fixed || a == ID || b == ID || a == b || PERM[c][fixed] == fixed) continue; Set<Integer> o = closure(a, b); if (o.size() != 6) continue; if (closure(a, b, c).size() != NE) continue; G[0] = a; G[1] = b; G[2] = c; break; }
        old = closure(G[0], G[1]); for (int e : old) if (PERM[e][fixed] != fixed) throw new IllegalStateException("sous-groupe"); }
    int prod(int[] w) { int s = ID; for (int g : w) s = MUL[s][G[g]]; return s; }
    static int prodWith(int[] w, int[] gens) { int s = ID; for (int g : w) s = MUL[s][gens[g]]; return s; }
    static int[] word(Random r, int L, int nGen) { int[] w = new int[L]; for (int i = 0; i < L; i++) w[i] = r.nextInt(nGen); return w; }
    /** mot contenant exactement nc occurrences de c (indice 2). */
    static int[] wordC(Random r, int L, int nc) { int[] w = word(r, L, 2); List<Integer> pos = new ArrayList<>(); for (int i = 0; i < L; i++) pos.add(i); Collections.shuffle(pos, r); for (int i = 0; i < nc; i++) w[pos.get(i)] = 2; return w; }

    // ---------------------------------------------------------------- modèle
    static final class Net { final ParamStore psE = new ParamStore(), psC = new ParamStore(), psH = new ParamStore(); final Embedding emb; final Mlp cmp; final Linear head; long compose = 0;
        Net(long seed) { Random r = new Random(seed * 131 + 17); emb = new Embedding(psE, "emb", 3, D, r); cmp = new Mlp(psC, "cmp", 2 * D, 128, D, r); head = new Linear(psH, "head", D, NP * NP, r); }
        Mat leaf(int g) { return AbsNet.lnc(emb.lookup(g)); }
        Mat compose(Mat a, Mat b) { compose++; return AbsNet.lnc(cmp.forward(Ops.concatCols(Arrays.asList(a, b)))); }
        Mat tree(int[] w, int lo, int hi, Random r, int mode) { if (hi - lo == 1) return leaf(w[lo]); int k = mode == 0 ? lo + 1 + r.nextInt(hi - lo - 1) : mode == 1 ? (lo + hi) / 2 : hi - 1; return compose(tree(w, lo, k, r, mode), tree(w, k, hi, r, mode)); }
        Mat loss(Mat z, int target) { Mat lg = head.forward(z); int[] img = PERM[target]; Mat l = null; for (int i = 0; i < NP; i++) { Mat c = Ops.crossEntropyRows(Ops.sliceCols(lg, NP * i, NP * i + NP), new int[] { img[i] }); l = l == null ? c : Ops.add(l, c); } return l; }
        int predict(Mat z) { Mat lg = head.forward(z); int[] img = new int[NP]; for (int i = 0; i < NP; i++) { int b = 0; for (int j = 1; j < NP; j++) if (lg.get(0, NP * i + j) > lg.get(0, NP * i + b)) b = j; img[i] = b; } Integer k = IDX.get(Arrays.toString(img)); return k == null ? -1 : k; }
        void copyFrom(Net o) { for (ParamStore[] pp : new ParamStore[][] { { o.psE, psE }, { o.psC, psC }, { o.psH, psH } }) for (int i = 0; i < pp[0].all().size(); i++) System.arraycopy(pp[0].all().get(i).v, 0, pp[1].all().get(i).v, 0, pp[0].all().get(i).v.length); }
        long count(ParamStore... ps) { long n = 0; for (ParamStore p : ps) n += p.count(); return n; } }
    static void step(ParamStore ps, int n, double lr) { ps.scaleGrad(1.0 / n); ps.clipGlobalNorm(1.0); if (!ps.allFinite()) throw new IllegalStateException("non fini"); ps.adamStep(lr); }
    static double warm(int st) { return 1e-3 * Math.min(1.0, (st + 1) / 100.0); }

    void trainOld(Net n, int upd, long seed, List<int[]> buffer) { Random r = new Random(seed * 7 + 3); for (int st = 0; st < upd; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); for (int b = 0; b < 32; b++) { int[] w = word(r, 1 + r.nextInt(6), 2); if (buffer != null && buffer.size() < 512 && r.nextInt(16) == 0) buffer.add(w); Tape.reset(); Tape.backward(n.loss(n.tree(w, 0, w.length, r, 0), prod(w))); } double lr = warm(st); step(n.psE, 32, lr); step(n.psC, 32, lr); step(n.psH, 32, lr); } }

    /** observations d'acquisition : mots avec exactement un c : contexte (0–3) + c + suite (0–2). */
    List<int[]> acquisitionPool(long seed, int N) { Random r = new Random(seed * 13 + 1); List<int[]> p = new ArrayList<>(); Set<String> seen = new HashSet<>(); while (p.size() < N) { int a = r.nextInt(4), b = r.nextInt(3); int[] w = new int[a + 1 + b]; for (int i = 0; i < w.length; i++) w[i] = r.nextInt(2); w[a] = 2; if (seen.add(Arrays.toString(w))) p.add(w); } return p; }
    /** identifiabilité : nombre de permutations candidates pour c cohérentes avec toutes les observations. */
    int consistentCandidates(List<int[]> pool) { int n = 0; for (int c = 0; c < NE; c++) { int[] gens = { G[0], G[1], c }; boolean ok = true; for (int[] w : pool) if (prodWith(w, gens) != prod(w)) { ok = false; break; } if (ok) n++; } return n; }
    int symbolicInduce(List<int[]> pool) { for (int c = 0; c < NE; c++) { int[] gens = { G[0], G[1], c }; boolean ok = true; for (int[] w : pool) if (prodWith(w, gens) != prod(w)) { ok = false; break; } if (ok) return c; } return -1; }

    // ---------------------------------------------------------------- évaluations
    static final class Res { double one, multi, old, slot13, slot31, slot33, rand8, left8, bal8, reuseStored, reuseRecomp; double compStored, compRecomp; }
    double acc(Net n, int N, long seed, int kind, int mode) { Random r = new Random(seed), rb = new Random(seed + 1); Set<String> poolS = poolStrings; int ok = 0, m = 0;
        while (m < N) { int[] w; switch (kind) { case 0: w = wordC(r, 2 + r.nextInt(5), 1); break; case 1: w = wordC(r, 4 + r.nextInt(5), 2 + r.nextInt(2)); break; case 2: w = word(r, 2 + r.nextInt(7), 2); break; default: w = wordC(r, 8, 1 + r.nextInt(3)); }
            if (kind != 2 && poolS.contains(Arrays.toString(w))) continue; m++; Tape.reset(); if (n.predict(n.tree(w, 0, w.length, rb, mode)) == prod(w)) ok++; } return (double) ok / N; }
    /** fermeture dans les deux arguments : compose(arbre(gauche), arbre(droite)), chaque côté contenant au moins un c. */
    double slot(Net n, int la, int lb, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { int[] L = wordC(r, la, 1 + (la > 2 ? r.nextInt(2) : 0)), R = wordC(r, lb, 1 + (lb > 2 ? r.nextInt(2) : 0)); Tape.reset(); Mat z = n.compose(n.tree(L, 0, la, r, 0), n.tree(R, 0, lb, r, 0)); if (n.predict(z) == MUL[prod(L)][prod(R)]) ok++; } return (double) ok / N; }
    /** réutilisation : 4 macros contenant c (longueur 3) compilées en vecteurs stockés ; usage = contexte (1–3) ∘ macro ∘ générateur ; comparé au recalcul de la définition. */
    double[] reuse(Net n, int N, long seed) { Random r = new Random(seed); List<int[]> defs = new ArrayList<>(); List<Mat> stored = new ArrayList<>(); for (int k = 0; k < 4; k++) { int[] d = wordC(r, 3, 1); defs.add(d); Tape.reset(); Mat z = n.tree(d, 0, 3, r, 1); stored.add(Ops.constant(MlcS1Rep.toArr(z))); }
        int okS = 0, okR = 0; long c0 = n.compose; for (int i = 0; i < N; i++) { int[] c = word(r, 1 + r.nextInt(3), 3); int k = r.nextInt(4); int g = r.nextInt(3); int tgt = MUL[MUL[prod(c)][prod(defs.get(k))]][G[g]]; Tape.reset(); Mat zc = n.tree(c, 0, c.length, r, 0); if (n.predict(n.compose(n.compose(zc, stored.get(k)), n.leaf(g))) == tgt) okS++; } long cS = n.compose - c0;
        Random r2 = new Random(seed); for (int k = 0; k < 4; k++) { wordC(r2, 3, 1); } c0 = n.compose; Random r3 = new Random(seed + 5); for (int i = 0; i < N; i++) { int[] c = word(r3, 1 + r3.nextInt(3), 3); int k = r3.nextInt(4); int g = r3.nextInt(3); int tgt = MUL[MUL[prod(c)][prod(defs.get(k))]][G[g]]; Tape.reset(); Mat zc = n.tree(c, 0, c.length, r3, 0); if (n.predict(n.compose(n.compose(zc, n.tree(defs.get(k), 0, 3, r3, 1)), n.leaf(g))) == tgt) okR++; } long cR = n.compose - c0;
        return new double[] { (double) okS / N, (double) okR / N, (double) cS / N, (double) cR / N }; }
    Set<String> poolStrings = new HashSet<>();
    Res evaluate(Net n) { Res e = new Res(); e.one = acc(n, 300, 11, 0, 0); e.multi = acc(n, 300, 12, 1, 0); e.old = acc(n, 300, 13, 2, 0); e.slot13 = slot(n, 1, 3, 300, 14); e.slot31 = slot(n, 3, 1, 300, 15); e.slot33 = slot(n, 3, 3, 300, 16);
        e.rand8 = acc(n, 300, 17, 3, 0); e.bal8 = acc(n, 300, 17, 3, 1); e.left8 = acc(n, 300, 17, 3, 2); double[] ru = reuse(n, 300, 18); e.reuseStored = ru[0]; e.reuseRecomp = ru[1]; e.compStored = ru[2]; e.compRecomp = ru[3]; return e; }
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }
    static String fmt(Res e) { return "nouvelle_1c=" + f3(e.one) + " compositions_2-3c=" + f3(e.multi) + " anciennes=" + f3(e.old) + " | fermeture u×c3=" + f3(e.slot13) + " c3×u=" + f3(e.slot31) + " c3×c3=" + f3(e.slot33) + " | L8 aleatoire=" + f3(e.rand8) + " equilibre=" + f3(e.bal8) + " gauche=" + f3(e.left8) + " | reutilisation stockee=" + f3(e.reuseStored) + " recalcul=" + f3(e.reuseRecomp) + " compositions/usage stockee=" + f3(e.compStored) + " recalcul=" + f3(e.compRecomp); }

    /** acquisition : cond ∈ {A0, A0r, A1, A2, A5} ; renvoie [mises à jour, exemples, paramètres mis à jour]. */
    long[] acquire(Net n, String cond, List<int[]> pool, List<int[]> buffer, int upd, long seed) { Random r = new Random(seed * 29 + 7); Random ri = new Random(seed * 3 + 1); for (int k = 0; k < D; k++) n.emb.E.v[2 * D + k] = ri.nextGaussian() * 0.1;
        boolean trainE = true, trainC = cond.equals("A1") || cond.equals("A2"), trainH = cond.equals("A0r") || cond.equals("A1") || cond.equals("A2"); long ex = 0;
        for (int st = 0; st < upd; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); for (int b = 0; b < 32; b++) { int[] w; if (cond.equals("A5")) w = word(r, 1 + r.nextInt(6), 3); else if (cond.equals("A2") && b % 2 == 1) w = buffer.get(r.nextInt(buffer.size())); else w = pool.get(r.nextInt(pool.size())); ex++; Tape.reset(); Tape.backward(n.loss(n.tree(w, 0, w.length, r, 0), prod(w))); }
            if (!trainC) n.psC.zeroGrad(); if (!trainH) n.psH.zeroGrad(); if (trainE && !trainC) { for (int k = 0; k < 2 * D; k++) n.emb.E.g[k] = 0; } // A0/A0r/A5 : seul le plongement de c (et la lecture pour A0r)
            double lr = warm(st); step(n.psE, 32, lr); if (trainC) step(n.psC, 32, lr); if (trainH) step(n.psH, 32, lr); }
        long params = D + (trainC ? n.count(n.psC) + 2 * D : 0) + (trainH ? n.count(n.psH) : 0); return new long[] { upd, ex, params }; }


    /** diagnostic post hoc (non préenregistré) : séparer limite d'architecture et limite des données d'acquisition. */
    interface Sampler { int[] draw(Random r, int b); }
    void trainWith(Net n, int upd, long seed, Sampler sm) { Random r = new Random(seed); for (int st = 0; st < upd; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); for (int b = 0; b < 32; b++) { int[] w = sm.draw(r, b); Tape.reset(); Tape.backward(n.loss(n.tree(w, 0, w.length, r, 0), prod(w))); } double lr = warm(st); step(n.psE, 32, lr); step(n.psC, 32, lr); step(n.psH, 32, lr); } }
    List<int[]> multiPool(long seed, int N) { Random r = new Random(seed * 17 + 3); List<int[]> p = new ArrayList<>(); Set<String> seen = new HashSet<>(); while (p.size() < N) { int L = 2 + r.nextInt(5); int[] w = wordC(r, L, 1 + r.nextInt(Math.min(3, L))); if (seen.add(Arrays.toString(w))) p.add(w); } return p; }
    static void diag(long init, long world, int upd0, int updA) { AcqExt w = new AcqExt(world); long t0 = System.currentTimeMillis(); List<int[]> pool = w.acquisitionPool(world * 100 + init, 96); for (int[] p : pool) w.poolStrings.add(Arrays.toString(p)); List<int[]> mpool = w.multiPool(world * 100 + init, 96);
        System.out.println("ACQEXT_DIAG init=" + init + " monde=" + world + " (post hoc, exploratoire)");
        { Net n = new Net(init + 2000); w.trainWith(n, upd0 + updA, init * 5 + 1, (r, b) -> word(r, 1 + r.nextInt(6), 3)); System.out.println("DIAG D3full (depuis zero, mots quelconques sur {a,b,c}, donnees illimitees) | " + fmt(w.evaluate(n))); }
        Net base = new Net(init); List<int[]> buffer = new ArrayList<>(); w.trainOld(base, upd0, init, buffer);
        { Net n = new Net(init); n.copyFrom(base); Random ri = new Random(init * 3 + 1); for (int k = 0; k < D; k++) n.emb.E.v[2 * D + k] = ri.nextGaussian() * 0.1; w.trainWith(n, updA, init * 5 + 2, (r, b) -> b % 2 == 1 ? buffer.get(r.nextInt(buffer.size())) : mpool.get(r.nextInt(mpool.size()))); System.out.println("DIAG D2m (A2 avec 96 observations a 1-3 c) | " + fmt(w.evaluate(n))); }
        { Net n = new Net(init); n.copyFrom(base); Random ri = new Random(init * 3 + 1); for (int k = 0; k < D; k++) n.emb.E.v[2 * D + k] = ri.nextGaussian() * 0.1; w.trainWith(n, updA, init * 5 + 3, (r, b) -> b % 2 == 1 ? buffer.get(r.nextInt(buffer.size())) : word(r, 1 + r.nextInt(6), 3)); System.out.println("DIAG D2f (A2 avec experiences nouvelles illimitees sur {a,b,c}) | " + fmt(w.evaluate(n))); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }

    public static void main(String[] a) { if (a[0].equals("diag")) { diag(Long.parseLong(a[1]), Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4])); return; } if (a[0].equals("verify")) { for (int i = 1; i < a.length; i++) { AcqExt w = new AcqExt(Long.parseLong(a[i])); System.out.println("monde=" + a[i] + " fixe=" + w.fixed + " a=" + Arrays.toString(PERM[w.G[0]]) + " b=" + Arrays.toString(PERM[w.G[1]]) + " c=" + Arrays.toString(PERM[w.G[2]]) + " |<a,b>|=" + closure(w.G[0], w.G[1]).size() + " (tous fixent " + w.fixed + ") |<a,b,c>|=" + closure(w.G).size());
                List<int[]> pool = w.acquisitionPool(Long.parseLong(a[i]), 96); System.out.println("   identifiabilite : candidats pour c coherents avec les 96 observations d'acquisition = " + w.consistentCandidates(pool) + " ; avec 8 observations = " + w.consistentCandidates(pool.subList(0, 8)) + " ; avec 2 = " + w.consistentCandidates(pool.subList(0, 2)));
                Random r = new Random(9); int sub = 0; for (int t = 0; t < 20000; t++) { int[] ww = word(r, 1 + r.nextInt(6), 2); for (int lo = 0; lo < ww.length; lo++) for (int hi = lo + 1; hi <= ww.length; hi++) if (!w.old.contains(w.prod(Arrays.copyOfRange(ww, lo, hi)))) sub++; } System.out.println("   sous-mots d'entrainement initial hors du sous-groupe (doit valoir 0) = " + sub); } return; }
        long init = Long.parseLong(a[0]), world = Long.parseLong(a[1]); int upd0 = Integer.parseInt(a[2]), updA = Integer.parseInt(a[3]); AcqExt w = new AcqExt(world); long t0 = System.currentTimeMillis();
        List<int[]> pool = w.acquisitionPool(world * 100 + init, 96); for (int[] p : pool) w.poolStrings.add(Arrays.toString(p));
        System.out.println("ACQEXT init=" + init + " monde=" + world + " fixe=" + w.fixed + " c=" + Arrays.toString(PERM[w.G[2]]) + " |<a,b>|=" + w.old.size() + " |<a,b,c>|=" + closure(w.G).size() + " observations_acquisition=" + pool.size() + " candidats_coherents=" + w.consistentCandidates(pool));
        Net base = new Net(init); List<int[]> buffer = new ArrayList<>(); w.trainOld(base, upd0, init, buffer); long tOld = (System.currentTimeMillis() - t0) / 1000;
        System.out.println("INITIAL (avant c) secs=" + tOld + " mises_a_jour=" + upd0 + " exemples=" + 32L * upd0 + " | anciennes=" + f3(w.acc(base, 300, 13, 2, 0)) + " L8_anciennes_aleatoire=" + f3(w.acc(base, 300, 19, 2, 0)) + " tampon=" + buffer.size());
        for (String cond : new String[] { "A0", "A0r", "A1", "A2", "A5" }) { Net n = new Net(init); n.copyFrom(base); long t1 = System.currentTimeMillis(); long c0 = n.compose; long[] cost = w.acquire(n, cond, pool, buffer, updA, init); long comp = n.compose - c0;
            System.out.println("COND " + cond + " | " + fmt(w.evaluate(n)) + " | COUT mises_a_jour=" + cost[0] + " exemples=" + cost[1] + " parametres_mis_a_jour=" + cost[2] + " compositions=" + comp + " secs=" + (System.currentTimeMillis() - t1) / 1000); }
        { Net n = new Net(init + 1000); long t1 = System.currentTimeMillis(); Random r = new Random(init * 7 + 3); long c0 = n.compose; for (int st = 0; st < upd0 + updA; st++) { n.psE.zeroGrad(); n.psC.zeroGrad(); n.psH.zeroGrad(); for (int b = 0; b < 32; b++) { int[] ww = b % 2 == 0 ? word(r, 1 + r.nextInt(6), 2) : pool.get(r.nextInt(pool.size())); Tape.reset(); Tape.backward(n.loss(n.tree(ww, 0, ww.length, r, 0), w.prod(ww))); } double lr = warm(st); step(n.psE, 32, lr); step(n.psC, 32, lr); step(n.psH, 32, lr); }
            System.out.println("COND A3 | " + fmt(w.evaluate(n)) + " | COUT mises_a_jour=" + (upd0 + updA) + " exemples=" + 32L * (upd0 + updA) + " parametres_mis_a_jour=" + n.count(n.psE, n.psC, n.psH) + " compositions=" + (n.compose - c0) + " secs=" + (System.currentTimeMillis() - t1) / 1000); }
        { int c = w.symbolicInduce(pool); System.out.println("COND A4 symbolique : c_induit=" + Arrays.toString(PERM[c]) + " exact=" + (c == w.G[2]) + " | toutes evaluations = " + (c == w.G[2] ? "1.000" : "echec") + " | COUT verifications=" + (24L * pool.size()) + " stockage=1 entier"); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
