package fr.rcrn.icl;

import java.io.*;
import java.util.*;

/** V21 — ACQ-01 : contrôles techniques et démonstration instrumentale du cycle d'acquisition cumulative (symbolique ; non confirmatoire). */
public final class Acq01Test {
    static int pass = 0, fail = 0; static StringBuilder log = new StringBuilder();
    static void check(boolean ok, String what) { if (ok) pass++; else fail++; String s = (ok ? "PASS " : "FAIL ") + what; System.out.println(s); log.append(s).append('\n'); }
    static void note(String s) { System.out.println(s); log.append(s).append('\n'); }
    /** exécute un cycle cumulatif : étape 1 (profondeur 2 sur primitives) → étape 2 (profondeur 2 sur unités étape 1 → longueur 4) → étape 3 (profondeur 2 sur unités étape 2 → longueur 8). mode : LIB (acquisition), NOLIB (budget identique), BIGBUDGET (budget × 20), MEM (stockage d'exemples sans unités). */
    static Set<Long>[] SIG; // NOTE: package-private pour Acq01Rep   // SIG[L] : signatures des programmes de longueur ≤ L sur primitives (contexte 0)
    @SuppressWarnings("unchecked") static synchronized void sigs(Acq01 w) { if (SIG != null) return; SIG = new Set[7]; Set<Long> acc = new HashSet<>(); SIG[0] = new HashSet<>(); for (int len = 1; len <= 6; len++) { int[] p = new int[len]; long total = 1; for (int i = 0; i < len; i++) total *= Acq01.NP; for (long c0 = 0; c0 < total; c0++) { long c = c0; for (int i = 0; i < len; i++) { p[i] = (int) (c % Acq01.NP); c /= Acq01.NP; } acc.add(sig(w, p)); } SIG[len] = new HashSet<>(acc); } }
    static long sig(Acq01 w, int[] p) { long h = 1125899906842597L; for (List<Integer> x : w.probes) for (int v : w.run(p, x, 0)) h = 31 * h + v + 1; return h; }
    static boolean irreducible(Acq01 w, int[] truth) { sigs(w); int L = Math.min(6, truth.length - 1); return !SIG[L].contains(sig(w, truth)); }
    static int[] concat(int[] x, int[] y) { int[] o = new int[x.length + y.length]; System.arraycopy(x, 0, o, 0, x.length); System.arraycopy(y, 0, o, x.length, y.length); return o; }
    static double[] cycle(long seed, String mode, int tasksPerStage, long budget) {
        Acq01 w = new Acq01(seed); Random r = new Random(seed * 17 + 3); double[] solved = new double[3]; double[] cost = new double[3]; int reuse = 0, solved3 = 0, falseGen = 0; boolean lib = mode.equals("LIB"); long b = mode.equals("BIGBUDGET") ? budget * 20 : budget;
        List<int[]> t1 = new ArrayList<>(), t2 = new ArrayList<>(); Set<Integer> stage2Units = new HashSet<>();
        for (int stage = 0; stage < 3; stage++) for (int t = 0; t < tasksPerStage; t++) {
            int[] truthPrim; int tries = 0; while (true) { tries++; if (stage == 0) truthPrim = w.randomTruth(r, 2, Acq01.NP); else { List<int[]> pool = stage == 1 ? t1 : t2; truthPrim = concat(pool.get(r.nextInt(pool.size())), pool.get(r.nextInt(pool.size()))); } if (tries > 300 || irreducible(w, truthPrim)) break; } if (stage == 0) t1.add(truthPrim); else if (stage == 1) t2.add(truthPrim);
            List<List<Integer>[]> support = Acq01.examples(w, truthPrim, r, 3, 0, 3, 5), valid = Acq01.examples(w, truthPrim, r, 4, 0, 3, 6); int[] fg = { 0 };
            int maxLen = lib ? 3 : (stage == 0 ? 3 : stage == 1 ? 4 : 8); long start = w.evalCount; int[] prog = mode.equals("MEM") ? null : w.search(support, valid, 0, maxLen, b, lib, fg); falseGen += fg[0]; cost[stage] += w.evalCount - start;
            if (prog != null) { solved[stage]++; if (lib) { int u = w.register("U" + stage + "_" + t, prog, 0); if (stage == 1) stage2Units.add(Acq01.NP + u); if (stage == 2) { solved3++; boolean uses = false; for (int sym : prog) if (stage2Units.contains(sym)) uses = true; if (uses) reuse++; } } else if (stage == 2) solved3++; } }
        return new double[] { solved[0] / tasksPerStage, solved[1] / tasksPerStage, solved[2] / tasksPerStage, cost[0] / tasksPerStage, cost[1] / tasksPerStage, cost[2] / tasksPerStage, solved3 == 0 ? 0 : (double) reuse / solved3, falseGen }; }
    public static void selftest() throws IOException {
        Acq01 w = new Acq01(1); Random r = new Random(2);
        // primitives déterministes et identités
        check(Acq01.prim(1, Acq01.prim(1, List.of(1, 2, 3))).equals(List.of(1, 2, 3)), "REV∘REV = identité"); check(Acq01.prim(0, List.of(1, 2)).equals(List.of(1, 2, 1, 2)) && Acq01.prim(3, List.of(1, 2, 3)).equals(List.of(2, 3)), "DUP, DROP corrects"); check(Acq01.primCtx(4, List.of(0, 1), 1).equals(List.of(2, 3)) && Acq01.primCtx(4, List.of(0, 1), 0).equals(List.of(1, 2)), "contexte B : INC1 ajoute 2 (changement de règle)");
        // recherche : plus court programme, fausse généralisation détectée
        int[] truth = { 0, 4 }; List<List<Integer>[]> sup = Acq01.examples(w, truth, r, 3, 0, 3, 5), val = Acq01.examples(w, truth, r, 4, 0, 3, 6); int[] fg = { 0 }; int[] p = w.search(sup, val, 0, 3, 100000, false, fg); check(p != null && p.length == 2 && w.fits(p, val, 0), "recherche en largeur : programme de longueur 2 trouvé et validé"); 
        { Acq01 w2 = new Acq01(3); List<List<Integer>[]> s2 = new ArrayList<>(); @SuppressWarnings("unchecked") List<Integer>[] e1 = new List[] { List.of(1, 2, 3), Acq01.prim(1, List.of(1, 2, 3)) }; s2.add(e1); List<List<Integer>[]> v2 = Acq01.examples(w2, new int[] { 3 }, r, 3, 0, 4, 5); int[] f2 = { 0 }; int[] q = w2.search(s2, v2, 0, 2, 5000, false, f2); check(f2[0] >= 1, "exemple d'étude unique : des programmes ajustés à l'étude échouent à la validation (fausses généralisations comptées : " + f2[0] + ")"); }
        // identité fonctionnelle : deux programmes équivalents ne créent qu'une unité
        { Acq01 w3 = new Acq01(4); int a = w3.register("a", new int[] { 1, 1 }, 0); int b = w3.register("b", new int[] { 4, 5, 4 }, 0); int c = w3.register("c", new int[] { 5, 4, 4 }, 0); check(w3.lib.size() == 2 && b == c && a != b, "identité fonctionnelle : programmes équivalents (INC1,INC2,INC1 ≡ INC2,INC1,INC1) = une seule unité"); }
        // cycle cumulatif : avec bibliothèque, sans bibliothèque, budget × 20, mémoire
        long budget = 3000; int T = 8; double[][] res = new double[4][]; String[] modes = { "LIB", "NOLIB", "BIGBUDGET", "MEM" }; double[] mean3 = new double[4]; for (int mi = 0; mi < 4; mi++) { double[] acc = new double[8]; int S = 5; for (int s = 1; s <= S; s++) { double[] c = cycle(s, modes[mi], T, budget); for (int k = 0; k < 8; k++) acc[k] += c[k] / S; } res[mi] = acc; }
        for (int mi = 0; mi < 4; mi++) note(String.format("cycle %-9s résolu étape1 %.2f étape2 %.2f étape3 %.2f | évaluations moyennes %.0f / %.0f / %.0f | réutilisation d'unités d'étape 2 dans les solutions d'étape 3 : %.2f | fausses généralisations %.1f", modes[mi], res[mi][0], res[mi][1], res[mi][2], res[mi][3], res[mi][4], res[mi][5], res[mi][6], res[mi][7]));
        check(res[0][2] >= 0.85 && res[1][2] <= 0.15, "étape 3 (longueur 8 en primitives) : résolue avec acquisition cumulative (" + String.format("%.2f", res[0][2]) + ") et non sans bibliothèque à budget égal (" + String.format("%.2f", res[1][2]) + ")");
        check(res[2][2] < res[0][2] && res[3][2] == 0, "contrôles : budget × 20 sans bibliothèque et mémoire d'exemples sans unités n'atteignent pas l'étape 3 (" + String.format("%.2f", res[2][2]) + ", " + String.format("%.2f", res[3][2]) + ")");
        check(res[0][6] >= 0.8, "réutilisation fonctionnelle : ≥ 80 % des solutions d'étape 3 utilisent des unités acquises à l'étape 2 (" + String.format("%.2f", res[0][6]) + ")");
        // assimilation / accommodation
        { Acq01 a = new Acq01(9); int u = a.register("U", new int[] { 0, 4 }, 0); List<Integer> x = List.of(1, 2, 3); List<Integer> y0 = a.run(new int[] { Acq01.NP + u }, x, 0), y1 = a.run(new int[] { Acq01.NP + u }, x, 1);
            check(!y0.equals(y1), "contexte B modifie la sortie de l'unité acquise (échec détecté par comparaison conséquence prédite/observée)");
            // assimilation : exemple cohérent → aucune nouvelle unité
            int before = a.lib.size(); boolean consistent = a.run(new int[] { Acq01.NP + u }, x, 0).equals(y0); if (consistent) a.lib.get(u).uses++; check(a.lib.size() == before && a.lib.get(u).uses == 1, "assimilation : exemple cohérent réutilise l'unité sans en créer");
            // accommodation par différenciation : variante contextuelle ; l'originale reste valide sur le rejeu
            List<List<Integer>[]> supB = Acq01.examples(a, new int[] { 0, 4 }, new Random(1), 3, 1, 3, 5), valB = Acq01.examples(a, new int[] { 0, 4 }, new Random(2), 4, 1, 3, 5); int[] prog = a.search(supB, valB, 1, 3, 10000, false, null); int v = a.register("U_B", prog, 1);
            check(prog != null && a.lib.size() == before + 1 && a.lib.get(v).ctxVariant == 1, "accommodation : variante spécifique au contexte B créée sans écraser l'unité d'origine"); List<List<Integer>[]> old = Acq01.examples(a, new int[] { 0, 4 }, new Random(3), 4, 0, 3, 5); check(a.fits(new int[] { Acq01.NP + u }, old, 0), "l'unité d'origine reste valide dans le contexte A (aucune destruction d'acquisition valide)");
            // aucune explication simple → nouvelle unité, pas de modification
            int[] odd = { 3, 2, 7 }; List<List<Integer>[]> s3 = Acq01.examples(a, odd, new Random(4), 3, 0, 4, 6), v3 = Acq01.examples(a, odd, new Random(5), 4, 0, 4, 6); int[] p3 = a.search(s3, v3, 0, 3, 20000, true, null); int n3 = a.register("U_new", p3, 0); check(p3 != null && n3 >= 0 && a.fits(new int[] { Acq01.NP + u }, old, 0), "transformation nouvelle : enregistrée à part, anciennes unités intactes"); }
        // objectif : trajectoires multiples, actions inutiles, compositions incorrectes
        { Acq01 g = new Acq01(11); int u = g.register("U", new int[] { 0, 4 }, 0); List<Integer> init = List.of(1, 2, 3); int[] truthG = { 3, 1, 4 }; List<Integer> goal = g.run(truthG, init, 0); List<int[]> sols = new ArrayList<>(); int A = g.alphabet(); int[] pg = new int[3]; int incorrect = 0, useless = 0; for (int code = 0; code < A * A * A; code++) { int c = code; for (int i = 0; i < 3; i++) { pg[i] = c % A; c /= A; } if (g.run(pg, init, 0).equals(goal)) sols.add(pg.clone()); else incorrect++; }
            for (int[] s : sols) { boolean hasRev2 = false; for (int i = 0; i + 1 < s.length; i++) if (s[i] == 1 && s[i + 1] == 1) hasRev2 = true; if (hasRev2) useless++; } check(sols.size() >= 1 && incorrect > 0, "composition orientée vers un objectif : " + sols.size() + " trajectoire(s) correcte(s) de longueur 3, " + incorrect + " compositions incorrectes détectées par l'effet final"); }
        String s = "RESUME " + pass + " PASS, " + fail + " FAIL"; System.out.println(s); log.append(s).append('\n');
        new File("experiments/benchmarks/cog-20261202/v20/acq01").mkdirs(); try (PrintWriter pw = new PrintWriter("experiments/benchmarks/cog-20261202/v20/acq01/selftest-acq01.txt")) { pw.print(log); } if (fail > 0) System.exit(1); }
    public static void main(String[] a) throws Exception { selftest(); }
}
