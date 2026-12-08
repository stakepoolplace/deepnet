package fr.rcrn.icl;

import java.util.*;

/** Contrôles techniques de Seg07 (SEG-NEURAL) : catégories fonctionnelles, budgets et longueurs des propositions, récompense de N3 (sans frontières fournies), N3 apprend. */
public final class Seg07Test {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { long lex = 61; Seg05 W = new Seg05(lex); int[] w0 = W.trueWords.get(0), w1 = W.trueWords.get(1); int[] cat = new int[w0.length + w1.length]; System.arraycopy(w0, 0, cat, 0, w0.length); System.arraycopy(w1, 0, cat, w0.length, w1.length);
        check("catégorie : mot exact", Seg07.category(W, w0) == 0); check("catégorie : regroupement de deux mots", Seg07.category(W, cat) == 1);
        int[] cut = Arrays.copyOfRange(cat, 1, cat.length); check("catégorie : fragment chevauchant", Seg07.category(W, cut) == 2 || Seg07.category(W, cut) == 0);
        int N = 60; Map<String, List<int[]>> P = new LinkedHashMap<>(); for (String s : new String[] { "N0", "N1", "N2", "N0n" }) P.put(s, Seg07.propose(W, s, 1, lex, N).cands);
        for (Map.Entry<String, List<int[]>> e : P.entrySet()) { Set<String> u = new HashSet<>(); boolean len = true; for (int[] c : e.getValue()) { u.add(Arrays.toString(c)); if (c.length < 2 || c.length > 8) len = false; } check(e.getKey() + " : budget N=" + N + " (" + e.getValue().size() + "), distincts, longueurs 2–8", e.getValue().size() == N && u.size() == N && len); }
        Set<Integer> l2 = new HashSet<>(); for (int[] c : P.get("N2")) l2.add(c.length); boolean inN2 = true; for (int[] c : P.get("N0n")) if (!l2.contains(c.length)) inN2 = false; check("N0n : longueurs tirées de la distribution de N2", inN2);
        double m1 = 0, m0 = 0; for (int[] c : P.get("N1")) m1 += c.length; for (int[] c : P.get("N0")) m0 += c.length; check("N0 : longueur moyenne proche de N1 (" + Seg07.f3(m0 / N) + " vs " + Seg07.f3(m1 / N) + ")", Math.abs(m0 - m1) / N < 0.6);
        check("N1 : rappel des vrais mots ≥ N0", W.recall(P.get("N1")) >= W.recall(P.get("N0")));
        // récompense N3 : coupures aux vraies frontières → 1 ; aucune coupure dans un flux long → 0
        Random r = new Random(4); Seg07.CutPolicy cp = new Seg07.CutPolicy(1); double rTrue = 0, rNone = 0, rRand = 0; int n = 0;
        for (int i = 0; i < 40; i++) { AbsWorld.Ex e = W.trainable(W.w.gen(r, 0, 3, 4)); int[] L = Seg05.letters(e); if (L.length <= 8) continue; boolean[] tb = Arrays.copyOf(Seg05.trueEnds(e), L.length - 1); boolean[] none = new boolean[tb.length], rnd = new boolean[tb.length]; for (int j = 0; j < rnd.length; j++) rnd[j] = r.nextDouble() < 0.3;
            rTrue += cp.reward(W, L, tb, new Random(i)); rNone += cp.reward(W, L, none, new Random(i)); rRand += cp.reward(W, L, rnd, new Random(i)); n++; }
        check("N3 récompense : vraies frontières = 1 (" + Seg07.f3(rTrue / n) + "), sans coupure = 0 (" + Seg07.f3(rNone / n) + "), coupures aléatoires < vraies (" + Seg07.f3(rRand / n) + ")", Math.abs(rTrue / n - 1) < 1e-9 && rNone == 0 && rRand < rTrue);
        check("N3 : requêtes d'expérience comptées", cp.queries > 0);
        List<int[]> corp = Seg07.corpus(W, lex * 1000 + 1, 2000); Seg07.Neural nn = Seg07.trainLM(corp, lex * 10 + 1, 600); Seg07.CutPolicy pol = new Seg07.CutPolicy(2); pol.train(W, nn, corp, 150, 9);
        double first = Double.parseDouble(pol.curve.get(0)), last = Double.parseDouble(pol.curve.get(pol.curve.size() - 1)); check("N3 : la récompense augmente (" + pol.curve + ")", last > first);
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
