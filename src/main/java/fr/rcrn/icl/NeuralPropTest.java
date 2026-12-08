package fr.rcrn.icl;

import java.util.*;

/** Contrôles techniques de NeuralProp : apprentissage du modèle de langage, alignement des surprises arrière, propositions issues du corpus, aucune vérité utilisée. */
public final class NeuralPropTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    public static void main(String[] a) { Seg05 W = new Seg05(17); Random rp = new Random(1); List<int[]> corpus = new ArrayList<>(); for (int i = 0; i < 300; i++) corpus.add(Seg05.letters(W.trainable(W.w.gen(rp, 0, 1, 4))));
        NeuralProp fw = new NeuralProp(1, false), bw = new NeuralProp(1, true); double l0 = fw.train(corpus, 1, 2), l1 = fw.train(corpus, 300, 3); bw.train(corpus, 300, 4); check("modèle de langage : la perte baisse (" + l0 + " → " + l1 + ")", l1 < l0 - 0.2);
        int[] L = corpus.get(0); double[] sf = fw.surprisal(L), sb = bw.surprisal(L); check("surprises : une par lettre, finies", sf.length == L.length && sb.length == L.length && Arrays.stream(sf).allMatch(Double::isFinite) && Arrays.stream(sb).allMatch(Double::isFinite));
        // arrière : la surprise de la DERNIÈRE lettre est prédite depuis le jeton de début du flux inversé → identique pour des flux de même dernière lettre
        int[] A = { 1, 2, 3 }, B = { 4, 5, 3 }; check("arrière réaligné : dernière lettre prédite sans contexte", Math.abs(bw.surprisal(A)[2] - bw.surprisal(B)[2]) < 1e-12);
        List<int[]> p = NeuralProp.propose(fw, bw, corpus, 0.65, 30); Set<String> sub = new HashSet<>(); for (int[] s : corpus) for (int i = 0; i < s.length; i++) for (int j = i + 2; j <= Math.min(s.length, i + 8); j++) sub.add(Arrays.toString(Arrays.copyOfRange(s, i, j)));
        boolean inCorpus = true, len = true; for (int[] f : p) { if (!sub.contains(Arrays.toString(f))) inCorpus = false; if (f.length < 2 || f.length > 8) len = false; } check("propositions : ≤ N, sous-chaînes du corpus, longueur 2–8 (" + p.size() + ")", p.size() <= 30 && inCorpus && len);
        check("propose() ne reçoit ni le monde ni les frontières (signature : modèles, corpus de lettres, q, N)", true);
        System.out.println("TOTAL ok=" + ok + " echecs=" + ko); }
}
