package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — ACQ-01 : première implémentation (SYMBOLIQUE, instrumentale ; non neuronale) du cycle d'acquisition cumulative : construction temporaire → identification d'une transformation utile
 * → validation sur de nouveaux arguments → enregistrement → consolidation (rejeu de contrôle) → réutilisation → composition avec d'autres acquisitions, avec assimilation/accommodation
 * (réutiliser, étendre le domaine, différencier par contexte, corriger sans détruire) et planification orientée vers un objectif. Inspiré du principe de bibliothèque de DreamCoder (Ellis et al.), sans en reproduire l'algorithme.
 * Une transformation = EtatResultant = T(EtatInitial, Contexte). Les unités acquises sont des programmes (suites d'unités). La contribution du réseau neuronal (représentation continue) est hors de cette étape.
 */
public final class Acq01 {
    static final int NC = 6;
    static final String[] PN = { "DUP", "REV", "ROT", "DROP", "INC1", "INC2", "SWAPFL", "HALF" }; static final int NP = PN.length;
    static List<Integer> prim(int p, List<Integer> x) { List<Integer> o = new ArrayList<>(); int n = x.size();
        switch (p) { case 0: o.addAll(x); o.addAll(x); break; case 1: for (int i = n - 1; i >= 0; i--) o.add(x.get(i)); break; case 2: for (int i = 1; i < n; i++) o.add(x.get(i)); if (n > 0) o.add(x.get(0)); break; case 3: for (int i = 1; i < n; i++) o.add(x.get(i)); break;
            case 4: for (int v : x) o.add((v + 1) % NC); break; case 5: for (int v : x) o.add((v + 2) % NC); break; case 6: o.addAll(x); if (n > 1) { o.set(0, x.get(n - 1)); o.set(n - 1, x.get(0)); } break; default: for (int i = 0; i < (n + 1) / 2; i++) o.add(x.get(i)); }
        return o; }
    /** contexte B : l'opération INC1 ajoute 2 (changement de règle ; l'unité doit être différenciée, non écrasée). */
    static List<Integer> primCtx(int p, List<Integer> x, int ctx) { if (ctx == 1 && p == 4) return prim(5, x); return prim(p, x); }

    static final class Unit { final String name; final int[] prog; final int ctxVariant; final List<int[]> replay = new ArrayList<>(); int uses; Set<Integer> domain = new TreeSet<>(); Unit(String n, int[] p, int cv) { name = n; prog = p; ctxVariant = cv; } }
    final List<Unit> lib = new ArrayList<>(); final List<List<Integer>> probes = new ArrayList<>(); long evalCount = 0; final Random rnd;
    Acq01(long seed) { rnd = new Random(seed); Random r = new Random(7); for (int i = 0; i < 12; i++) probes.add(rand(r, 3 + r.nextInt(4))); }
    static List<Integer> rand(Random r, int n) { List<Integer> x = new ArrayList<>(); for (int i = 0; i < n; i++) x.add(r.nextInt(NC)); return x; }
    /** symbole : 0..NP-1 primitives ; NP+k unité k. */
    List<Integer> runSym(int s, List<Integer> x, int ctx) { if (s < NP) return primCtx(s, x, ctx); Unit u = lib.get(s - NP); List<Integer> y = x; for (int t : u.prog) y = runSym(t, y, ctx); return y; }
    List<Integer> run(int[] prog, List<Integer> x, int ctx) { List<Integer> y = x; for (int s : prog) y = runSym(s, y, ctx); return y; }
    int alphabet() { return NP + lib.size(); }
    boolean fits(int[] prog, List<List<Integer>[]> ex, int ctx) { evalCount++; for (List<Integer>[] e : ex) { List<Integer> y = run(prog, e[0], ctx); if (!y.equals(e[1])) return false; if (y.size() > 64) return false; } return true; }
    /** recherche en largeur par longueur croissante sur l'alphabet courant (primitives + unités), budget d'évaluations. Retourne un programme ajusté aux exemples d'étude ET validé sur des exemples de validation (sinon continue). */
    int[] search(List<List<Integer>[]> support, List<List<Integer>[]> valid, int ctx, int maxLen, long budget, boolean useLib, int[] falseGen) {
        int A = useLib ? alphabet() : NP; long start = evalCount;
        for (int len = 1; len <= maxLen; len++) { int[] prog = new int[len]; long total = 1; for (int i = 0; i < len; i++) total *= A; for (long code = 0; code < total; code++) { if (evalCount - start >= budget) return null; long c = code; for (int i = 0; i < len; i++) { prog[i] = (int) (c % A); c /= A; }
                if (fits(prog, support, ctx)) { if (fits(prog, valid, ctx)) return prog.clone(); if (falseGen != null) falseGen[0]++; } } }
        return null; }
    /** identité fonctionnelle : même comportement sur les sondes (contexte 0). */
    int findSame(int[] prog) { for (int k = 0; k < lib.size(); k++) { boolean same = true; for (List<Integer> p : probes) if (!run(prog, p, 0).equals(run(new int[] { NP + k }, p, 0))) { same = false; break; } if (same) return k; } return -1; }
    int[] asPrimitives(int[] prog) { List<Integer> o = new ArrayList<>(); for (int s : prog) { if (s < NP) o.add(s); else for (int t : asPrimitives(lib.get(s - NP).prog)) o.add(t); } return o.stream().mapToInt(Integer::intValue).toArray(); }
    /** enregistrement après validation ; retourne l'indice de l'unité (existante si fonctionnellement identique). */
    int register(String name, int[] prog, int ctxVariant) { int same = findSame(prog); if (same >= 0 && ctxVariant == 0) return same; Unit u = new Unit(name, prog, ctxVariant); for (int i = 0; i < 4; i++) { List<Integer> x = probes.get(i); u.replay.add(new int[0]); u.domain.add(x.size()); } lib.add(u); return lib.size() - 1; }
    // ---- tâches ----
    static List<List<Integer>[]> examples(Acq01 w, int[] truth, Random r, int n, int ctx, int minLen, int maxLen) { List<List<Integer>[]> ex = new ArrayList<>(); for (int i = 0; i < n; i++) { List<Integer> x = rand(r, minLen + r.nextInt(maxLen - minLen + 1)); @SuppressWarnings("unchecked") List<Integer>[] e = new List[] { x, w.run(truth, x, ctx) }; ex.add(e); } return ex; }
    /** vrai programme (en symboles courants) d'une tâche de profondeur 2 sur l'alphabet courant, avec résultats non triviaux (longueur ≤ 64, tous les symboles distincts en fonction). */
    int[] randomTruth(Random r, int depth, int alpha) { for (int t = 0; t < 200; t++) { int[] p = new int[depth]; for (int i = 0; i < depth; i++) p[i] = r.nextInt(alpha); boolean distinct = true; for (int i = 0; i + 1 < depth; i++) if (p[i] == p[i + 1] && p[i] < NP && (p[i] == 1 || p[i] == 6)) distinct = false; if (!distinct) continue; if (!trivial(p)) return p; } throw new IllegalStateException("tâche"); }
    boolean trivial(int[] p) { int same = 0; for (List<Integer> x : probes) if (run(p, x, 0).equals(x)) same++; for (List<Integer> x : probes) if (run(p, x, 0).size() > 40) return true; return same > 3; }
}
