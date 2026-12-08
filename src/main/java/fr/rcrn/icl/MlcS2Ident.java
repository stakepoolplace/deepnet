package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — MLC-S2 : identifiabilité symbolique de la transformation (sans entraînement). Espace d'hypothèses = celui du générateur : 12 transformations affines x → ±x + b (mod 6).
 * <ol>
 * <li>Épisodes du générateur (S2, D9 ; filtre d'unicité de la RÉPONSE actif) : proportion d'épisodes où la transformation interrogée est identifiée de façon unique, taille
 *     moyenne de l'ensemble compatible, et réponse unique (par construction).</li>
 * <li>Démonstrations tirées sans filtre (k = 1…5 entrées distinctes, transformation uniforme) : identification unique, taille de l'ensemble, plafond d'exactitude du solveur
 *     bayésien optimal (vote uniforme sur l'ensemble compatible) pour une requête de couleur uniforme, et pour une requête de couleur différente des entrées démontrées.</li>
 * <li>Effet de sélection du filtre d'unicité : part des tirages bruts à 2 démonstrations rejetés, et forme des épisodes ambigus acceptés.</li>
 * </ol>
 */
public final class MlcS2Ident {
    static final int NC = MlcS2.NC;
    static List<Integer> compatible(int[] xs, int[] ys) { List<Integer> c = new ArrayList<>(); for (int m = 0; m < 12; m++) { boolean ok = true; for (int i = 0; i < xs.length; i++) if (MlcS2.map(m, xs[i]) != ys[i]) ok = false; if (ok) c.add(m); } return c; }
    /** exactitude du vote bayésien uniforme sur l'ensemble compatible pour la requête q (réponse vraie de m0). */
    static double bayes(List<Integer> cs, int q, int m0) { int[] v = new int[NC]; for (int m : cs) v[MlcS2.map(m, q)]++; int best = 0; for (int c = 1; c < NC; c++) if (v[c] > v[best]) best = c; int nb = 0; for (int c = 0; c < NC; c++) if (v[c] == v[best]) nb++; return v[MlcS2.map(m0, q)] == v[best] ? 1.0 / nb : 0; }
    static String f3(double x) { return String.format(Locale.US, "%.3f", x); }

    public static void main(String[] a) { int N = 20000; System.out.println("IDENTIFIABILITE MLC-S2 (espace : 12 transformations ±x+b mod 6 ; N=" + N + " par cellule)");
        // 1. épisodes du générateur
        for (int st : new int[] { 2, 9 }) { Random r = new Random(100 + st); int uniqT = 0, uniqA = 0; double size = 0, bayesAcc = 0; int qEqDemoIn = 0, ambQEq = 0, amb = 0;
            for (int i = 0; i < N; i++) { MlcS2.Spec s = MlcS2.gen(r, new MlcS2.Opt(st)); int f = s.chain[0], m0 = s.fm[f]; int k = s.demo[f].length; int[] xs = new int[k], ys = new int[k]; for (int j = 0; j < k; j++) { xs[j] = s.pc[s.demo[f][j]]; ys[j] = MlcS2.map(m0, xs[j]); }
                List<Integer> cs = compatible(xs, ys); size += cs.size(); if (cs.size() == 1) uniqT++; else amb++; int q = s.pc[s.qws[0]]; Set<Integer> ans = new HashSet<>(); for (int m : cs) ans.add(MlcS2.map(m, q)); if (ans.size() == 1) uniqA++;
                bayesAcc += bayes(cs, q, m0); boolean eq = false; for (int x : xs) if (x == q) eq = true; if (eq) qEqDemoIn++; if (eq && cs.size() > 1) ambQEq++; }
            System.out.println("GENERATEUR " + (st == 2 ? "S2" : "D9") + " (2 demonstrations, filtre d'unicite de la reponse) : transformation_unique=" + f3(uniqT / (double) N) + " taille_moyenne_ensemble=" + f3(size / N)
                + " reponse_unique=" + f3(uniqA / (double) N) + " plafond_bayes=" + f3(bayesAcc / N) + " | requete_de_meme_couleur_qu_une_entree_demontree=" + f3(qEqDemoIn / (double) N) + " ; episodes_ambigus=" + amb + " dont requete_sur_entree_demontree=" + ambQEq); }
        // 1b. raccourci de copie appariée : si la couleur du mot interrogé est celle de l'entrée d'une démonstration de la fonction interrogée, la réponse est la sortie de cette démonstration
        for (int st : new int[] { 2, 9 }) { Random r = new Random(400 + st); int cov = 0, okAny = 0; double exp = 0;
            for (int i = 0; i < N; i++) { MlcS2.Spec s = MlcS2.gen(r, new MlcS2.Opt(st)); int f = s.chain[0], q = s.pc[s.qws[0]], ans = MlcS2.answerOf(s, s.qws[0]); boolean hit = false; for (int d : s.demo[f]) if (s.pc[d] == q) hit = true; if (hit) cov++;
                // variante sans identification de la fonction : sortie d'une démonstration quelconque (toutes fonctions) dont l'entrée a la couleur interrogée, au hasard
                List<Integer> outs = new ArrayList<>(); for (int g = 0; g < s.nf; g++) for (int d : s.demo[g]) if (s.pc[d] == q) outs.add(MlcS2.map(s.fm[g], s.pc[d])); if (!outs.isEmpty()) { int c = 0; for (int o : outs) if (o == ans) c++; exp += c / (double) outs.size(); } else exp += 1.0 / NC; }
            System.out.println("RACCOURCI " + (st == 2 ? "S2" : "D9") + " copie_appariee (fonction interrogee) : couverture=" + f3(cov / (double) N) + " exactitude_avec_hasard_ailleurs=" + f3((cov + (N - cov) / 6.0) / N) + " | copie_appariee sans identifier la fonction (toutes demos, vote) : exactitude_esperee=" + f3(exp / N)); }
        // 2. sans filtre : courbe selon le nombre de démonstrations (entrées distinctes)
        System.out.println("SANS_FILTRE k = nombre de demonstrations (entrees distinctes), transformation uniforme, requete uniforme | requete hors entrees demontrees");
        for (int k = 1; k <= 5; k++) { Random r = new Random(200 + k); int uniq = 0; double size = 0, b1 = 0, b2 = 0; int n2 = 0;
            for (int i = 0; i < N; i++) { int m0 = r.nextInt(12); List<Integer> cols = new ArrayList<>(); for (int c = 0; c < NC; c++) cols.add(c); Collections.shuffle(cols, r); int[] xs = new int[k], ys = new int[k]; for (int j = 0; j < k; j++) { xs[j] = cols.get(j); ys[j] = MlcS2.map(m0, xs[j]); }
                List<Integer> cs = compatible(xs, ys); size += cs.size(); if (cs.size() == 1) uniq++; int q = r.nextInt(NC); b1 += bayes(cs, q, m0); if (k < NC) { int q2 = cols.get(k + r.nextInt(NC - k)); b2 += bayes(cs, q2, m0); n2++; } }
            System.out.println("  k=" + k + " transformation_unique=" + f3(uniq / (double) N) + " taille_moyenne=" + f3(size / N) + " plafond_bayes_requete_uniforme=" + f3(b1 / N) + " plafond_bayes_requete_nouvelle=" + (n2 > 0 ? f3(b2 / n2) : "NA")); }
        // 3. effet de sélection du filtre d'unicité (2 démonstrations d'entrées distinctes, requête uniforme)
        { Random r = new Random(300); int rej = 0; for (int i = 0; i < N; i++) { int m0 = r.nextInt(12); int x1 = r.nextInt(NC), x2; do x2 = r.nextInt(NC); while (x2 == x1); int q = r.nextInt(NC); List<Integer> cs = compatible(new int[] { x1, x2 }, new int[] { MlcS2.map(m0, x1), MlcS2.map(m0, x2) }); Set<Integer> ans = new HashSet<>(); for (int m : cs) ans.add(MlcS2.map(m, q)); if (ans.size() > 1) rej++; }
            System.out.println("SELECTION 2 demonstrations : tirages rejetes par le filtre d'unicite de la reponse=" + f3(rej / (double) N) + " (ambiguite seulement si |x1-x2|=3 ; alors seules les requetes sur une entree demontree, ou de meme couleur, restent acceptees)"); }
        // 4. analytique
        System.out.println("ANALYTIQUE deux demonstrations x1!=x2 : eps*(x1-x2)=y1-y2 ; +1 et -1 tous deux compatibles ssi 2(x1-x2)=0 mod 6 ssi x1-x2=3 (proba 1/5 pour une paire distincte uniforme) ; alors les deux hypotheses donnent la meme reponse ssi q = x1 mod 3.");
    }
}
