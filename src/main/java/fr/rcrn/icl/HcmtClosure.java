package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 CLOSURE-01 — fermeture fonctionnelle de TREE (directive « Fermeture fonctionnelle des concepts… », §4).
 * Une sortie de TREE, c = TREE(a, b), est-elle une UNITÉ FONCTIONNELLE, c'est-à-dire interchangeable avec une unité réelle de même fonction h = g∘f ?
 *
 * Tests (COMP, VAL ; modèle hiérarchique à un niveau, TREE de réponse, entrée E) :
 *  - INTERCHANGEABILITÉ CAUSALE (transplantation à l'entrée du niveau conceptuel, consommée par l'attention conceptuelle ET par TREE) :
 *    la ligne E_k d'un épisode receveur est remplacée par un vecteur V ; la réponse attendue est celle de l'oracle symbolique avec f_k := h(V).
 *    Seules les substitutions DISCRIMINANTES sont comptées (réponse attendue ≠ réponse d'origine) : ignorer V donne 0 ; un modèle constant donne
 *    au plus la fréquence de la classe majoritaire des réponses attendues (rapportée). Contrôles : V = E_k (auto-transplantation, effet nul exact),
 *    V = unité réelle de fonction h (plafond de transplantation), V = composé TREE d'une paire DONNEUSE d'un autre épisode (réutilisation hors contexte),
 *    V = composé de profondeur 2 (TREE(TREE(a,b),c)), V = aléatoire de même norme. Rapport par rôle de la feuille dans l'arbre équilibré (argument gauche / droit).
 *  - RÉCUPÉRATION par similarité : plus proche voisin (cosinus) du composé dans le lexique des unités (lnc(E) moyen par mot) → fonction h ?
 *  - DÉCODABILITÉ : sonde linéaire de la fonction entraînée sur les unités, appliquée aux composés (≠ interchangeabilité).
 *  - PRÉDICTEUR conceptuel (si présent) : Pred_k après injection du composé contre après injection de l'unité réelle de même fonction (cosinus), référence : unité d'une autre fonction.
 * Les indices privilégiés (wordIds, fonctions) ne servent qu'à la mesure ; le modèle ne reçoit jamais l'identité des composés.
 */
public final class HcmtClosure {
    static String f3(double x) { return Hcmt.f3(x); }

    /** fonctions des unités d'un épisode COMP : fonction du mot, −1 pour une unité qui n'est pas un mot (jeton de structure en tête de contenu). */
    static int[] fids(HcmtWorld w, HcmtWorld.Episode e, Hcmt.In x) { List<HcmtDiag2.Unit> us = HcmtDiag2.units(e, x.ends, x.from); int[] f = new int[us.size()]; int nw = 0; for (int j = 0; j < f.length; j++) { int wid = wordOf(e, us.get(j)); f[j] = wid < 0 ? -1 : w.wordF[wid]; if (wid >= 0) nw++; } return nw >= 2 ? f : null; }
    /** mot d'une unité [a, b) : identifiant si l'unité couvre exactement un mot (frontières vraies), −1 sinon. */
    static int wordOf(HcmtWorld.Episode e, HcmtDiag2.Unit u) { int a = u.a(), b = u.b(); int wid = e.wordIds[a]; if (wid < 0) return -1; for (int t = a; t < b; t++) if (e.wordIds[t] != wid) return -1; if (e.unitEnds[b - 1] != 1 || (a > 0 && e.unitEnds[a - 1] != 1)) return -1; return wid; }
    /** oracle : état final = application successive des fonctions des mots à l'état initial x0 (réponse COMP) ; unités non-mots ignorées. */
    static int oracle(HcmtWorld w, int x0, int[] f) { int x = x0; for (int v : f) if (v >= 0) x = w.apply(v, x); return x; }
    /** côté de la feuille k dans l'arbre équilibré de Hcmt.Tree (r = null) : 0 = argument gauche, 1 = droit (au dernier embranchement). */
    static int side(int k, int lo, int hi) { int s = -1; while (hi - lo > 1) { int mid = (lo + hi) / 2; if (k < mid) { s = 0; hi = mid; } else { s = 1; lo = mid; } } return s; }
    static Mat row(double[] v) { return Ops.constant(new double[][] { v }); }
    static double norm(double[] v) { double s = 0; for (double x : v) s += x * x; return Math.sqrt(s); }
    static int argmax(Mat m) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(0, j) > m.get(0, b)) b = j; return b; }

    /** ligne j de l'entrée de TREE : lnc(Ev_j) (E) ou T_j (SE). */
    static double[] tin(Hcmt m, Hcmt.Level.Out o, int j) { if (m.cfg.treeIn.equals("E")) { Tape.reset(); return Hcmt.lnc(Ops.sliceRows(o.Ev, j, j + 1)).copyOfRow(0); } if (o.T == null) o.T = m.lv[0].treeInput(o, m.cfg.treeIn); return o.T.copyOfRow(j); }
    record Donor(double[] v, int h, int depth) { }

    public static String closure(Hcmt m, HcmtWorld w, int N, long seed) {
        if (m.cfg.flat || m.cfg.levels != 1 || !m.cfg.treeAns || !(m.cfg.treeIn.equals("E") || m.cfg.treeIn.equals("SE"))) return "CLOSURE non applicable (plat, plusieurs niveaux, sans TREE de réponse ou entrée de TREE ∉ {E, SE})";
        Hcmt.Level L = m.lv[0]; Random r = new Random(seed);
        // 1. lexique : E moyen par mot (espace d'entrée du niveau) et lnc(E) (espace d'entrée de TREE), sur TRAIN ; donneurs (composés) sur VAL
        Map<Integer, double[]> lexE = new HashMap<>(), lexT0 = new HashMap<>(); Map<Integer, Integer> cnt = new HashMap<>(); List<double[]> probeX = new ArrayList<>(); List<Integer> probeY = new ArrayList<>();
        for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.TRAIN, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(e); int[] f = fids(w, e, x); if (f == null) continue; Tape.reset(); Hcmt.Level.Out o = m.fwd(x, null, null).outs.get(0); if (o.J != f.length) continue;
            List<HcmtDiag2.Unit> us = HcmtDiag2.units(e, x.ends, x.from); for (int j = 0; j < o.J; j++) { if (f[j] < 0) continue; int wid = wordOf(e, us.get(j)); double[] v = o.E.copyOfRow(j); lexE.merge(wid, v.clone(), (p, q) -> { for (int d = 0; d < p.length; d++) p[d] += q[d]; return p; }); cnt.merge(wid, 1, Integer::sum);
                probeX.add(tin(m, o, j)); probeY.add(f[j]); double[] ti = tin(m, o, j); lexT0.merge(wid, ti.clone(), (p, q) -> { for (int d = 0; d < p.length; d++) p[d] += q[d]; return p; }); } }
        for (Map<Integer, double[]> lx : List.of(lexE, lexT0)) for (Map.Entry<Integer, double[]> en : lx.entrySet()) { double c = cnt.get(en.getKey()); for (int d = 0; d < en.getValue().length; d++) en.getValue()[d] /= c; }
        Map<Integer, List<Integer>> wordsOfF = new HashMap<>(); for (int wid : lexE.keySet()) wordsOfF.computeIfAbsent(w.wordF[wid], z -> new ArrayList<>()).add(wid);
        List<Donor> donors = new ArrayList<>(), donors2 = new ArrayList<>();
        for (int i = 0; i < N / 2; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(e); int[] f = fids(w, e, x); if (f == null || f.length < 3) continue; Tape.reset(); Hcmt.Level.Out o = m.fwd(x, null, null).outs.get(0); if (o.J != f.length) continue;
            List<Integer> js = new ArrayList<>(); for (int q = 0; q + 2 < o.J; q++) if (f[q] >= 0 && f[q + 1] >= 0 && f[q + 2] >= 0) js.add(q); if (js.isEmpty()) continue; int j = js.get(r.nextInt(js.size())); Mat a = row(tin(m, o, j)), b = row(tin(m, o, j + 1)), c = row(tin(m, o, j + 2)); Tape.reset(); Mat ab = L.tree.comp(a, b); Mat abc = L.tree.comp(ab, c);
            donors.add(new Donor(ab.copyOfRow(0), HcmtDiag2.compose(w, f[j], f[j + 1]), 1)); donors2.add(new Donor(abc.copyOfRow(0), HcmtDiag2.compose(w, HcmtDiag2.compose(w, f[j], f[j + 1]), f[j + 2]), 2)); }
        // 2. interchangeabilité causale
        String[] kinds = { "auto", "unite_reelle", "compose", "compose_prof2", "aleatoire" }; int K = kinds.length; int[][] ok = new int[K][2], n = new int[K][2]; int[] follow = new int[K]; int[] tot = new int[K]; double selfMax = 0; int sanity = 0, sanityN = 0;
        int[][] okT = new int[K][2], nT = new int[K][2]; int[] followT = new int[K], totT = new int[K]; Random rT = new Random(seed ^ 0x5DEECE66DL); int[] expCount = new int[HcmtWorld.NS]; int nExp = 0; double cosPredC = 0, cosPredO = 0; int nPred = 0; boolean hasPred = m.cfg.wConcept > 0;
        for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(e); int[] f = fids(w, e, x); if (f == null) continue; Tape.reset(); Hcmt.R R0 = m.fwd(x, null, null); Hcmt.Level.Out o = R0.outs.get(0); if (o.J != f.length) continue;
            sanityN++; if (oracle(w, e.x0, f) == e.answer) sanity++; int a0 = argmax(R0.ans); List<Integer> wk = new ArrayList<>(); for (int q = 0; q < o.J; q++) if (f[q] >= 0) wk.add(q); int k = wk.get(r.nextInt(wk.size())); int sd = side(k, 0, o.J);
            for (int t = 0; t < K; t++) { double[] V; int h; int wsel = -1;
                if (t == 0) { V = o.E.copyOfRow(k); h = f[k]; }
                else if (t == 1 || t == 2 || t == 3) { Donor d = null; for (int tries = 0; tries < 50; tries++) { Donor c = t == 3 ? donors2.get(r.nextInt(donors2.size())) : donors.get(r.nextInt(donors.size())); int[] g = f.clone(); g[k] = c.h(); if (oracle(w, e.x0, g) != oracle(w, e.x0, f) && (t != 1 || wordsOfF.containsKey(c.h()))) { d = c; break; } } if (d == null) continue;
                    h = d.h(); if (t == 1) { List<Integer> ws = wordsOfF.get(h); wsel = ws.get(r.nextInt(ws.size())); V = lexE.get(wsel).clone(); } else V = d.v().clone(); }
                else { V = new double[Hcmt.D]; double nr = norm(o.E.copyOfRow(k)); for (int dd = 0; dd < V.length; dd++) V[dd] = r.nextGaussian(); double s = nr / norm(V); for (int dd = 0; dd < V.length; dd++) V[dd] *= s; h = -1; }
                Hcmt.Interv iv = new Hcmt.Interv(); iv.ovLevel = 0; iv.ovIdx = k; iv.ovRow = row(V); Tape.reset(); Hcmt.R R1 = m.fwd(x, null, iv); int a1 = argmax(R1.ans);
                if (t > 0) { // ADDENDUM : même substitution injectée à l'ENTRÉE de TREE (seul TREE la consomme) ; espace des composés pour treeIn=SE
                    double[] VT; if (t == 1) VT = lexT0.get(wsel).clone(); else if (t == 2 || t == 3) VT = V; else { double[] tk = tin(m, o, k); VT = new double[tk.length]; for (int dd = 0; dd < VT.length; dd++) VT[dd] = rT.nextGaussian(); double s2 = norm(tk) / norm(VT); for (int dd = 0; dd < VT.length; dd++) VT[dd] *= s2; }
                    Hcmt.Interv it = new Hcmt.Interv(); it.ovTIdx = k; it.ovTRow = row(VT); Tape.reset(); int aT = argmax(m.fwd(x, null, it).ans); totT[t]++; if (aT == a0) followT[t]++;
                    if (h >= 0) { int[] g = f.clone(); g[k] = h; int y = oracle(w, e.x0, g); nT[t][sd]++; if (aT == y) okT[t][sd]++; } }
                if (t == 0) { for (int j = 0; j < R1.ans.c; j++) selfMax = Math.max(selfMax, Math.abs(R1.ans.get(0, j) - R0.ans.get(0, j))); continue; }
                tot[t]++; if (a1 == a0) follow[t]++;
                if (h >= 0) { int[] g = f.clone(); g[k] = h; int y = oracle(w, e.x0, g); n[t][sd]++; if (a1 == y) ok[t][sd]++; if (t == 2) { expCount[y]++; nExp++; } }
                if (t == 2 && hasPred && k + 1 < o.J) { // prédicteur : Pred_k après le composé contre après une unité réelle de même fonction, référence : autre fonction
                    List<Integer> ws = wordsOfF.get(h); if (ws != null) { int other; do other = r.nextInt(HcmtWorld.NW); while (w.wordF[other] == h || !lexE.containsKey(other));
                        Hcmt.Interv iu = new Hcmt.Interv(); iu.ovLevel = 0; iu.ovIdx = k; iu.ovRow = row(lexE.get(ws.get(0))); Tape.reset(); double[] pu = m.fwd(x, null, iu).outs.get(0).Pred.copyOfRow(k);
                        Hcmt.Interv io = new Hcmt.Interv(); io.ovLevel = 0; io.ovIdx = k; io.ovRow = row(lexE.get(other)); Tape.reset(); double[] po = m.fwd(x, null, io).outs.get(0).Pred.copyOfRow(k);
                        double[] pc = R1.outs.get(0).Pred.copyOfRow(k); cosPredC += HcmtRun.cos(pc, pu); cosPredO += HcmtRun.cos(po, pu); nPred++; } } } }
        int maj = 0; for (int c : expCount) maj = Math.max(maj, c);
        // 3. récupération par similarité et décodabilité
        List<double[]> lexT = new ArrayList<>(); List<Integer> lexF = new ArrayList<>(); for (Map.Entry<Integer, double[]> en : lexT0.entrySet()) { lexT.add(en.getValue()); lexF.add(w.wordF[en.getKey()]); }
        int nn1 = 0, nn2 = 0; List<double[]> cx = new ArrayList<>(); List<Integer> cy = new ArrayList<>(); for (Donor d : donors) { int b = 0; double bs = -2; for (int i = 0; i < lexT.size(); i++) { double c = HcmtRun.cos(d.v(), lexT.get(i)); if (c > bs) { bs = c; b = i; } } if (lexF.get(b) == d.h()) nn1++; cx.add(d.v()); cy.add(d.h()); }
        for (Donor d : donors2) { int b = 0; double bs = -2; for (int i = 0; i < lexT.size(); i++) { double c = HcmtRun.cos(d.v(), lexT.get(i)); if (c > bs) { bs = c; b = i; } } if (lexF.get(b) == d.h()) nn2++; }
        double dec = HcmtDiag2.probeAcc(probeX, probeY, cx, cy, HcmtWorld.NF);
        StringBuilder sb = new StringBuilder("CLOSURE treeIn=" + m.cfg.treeIn + " oracle_coherent=" + sanity + "/" + sanityN + " auto_transplantation_ecart_max=" + selfMax + " |");
        for (int t = 1; t < K; t++) { int nn = n[t][0] + n[t][1]; sb.append(" ").append(kinds[t]).append("=").append(f3(nn == 0 ? Double.NaN : (ok[t][0] + ok[t][1]) / (double) nn)).append(" (gauche ").append(f3(n[t][0] == 0 ? Double.NaN : ok[t][0] / (double) n[t][0])).append(", droite ").append(f3(n[t][1] == 0 ? Double.NaN : ok[t][1] / (double) n[t][1])).append(", n=").append(nn).append(", reponse_inchangee=").append(f3(tot[t] == 0 ? Double.NaN : follow[t] / (double) tot[t])).append(")"); }
        sb.append(" | entree_TREE:"); for (int t = 1; t < K; t++) { int nn = nT[t][0] + nT[t][1]; sb.append(" ").append(kinds[t]).append("_T=").append(f3(nn == 0 ? Double.NaN : (okT[t][0] + okT[t][1]) / (double) nn)).append(" (gauche ").append(f3(nT[t][0] == 0 ? Double.NaN : okT[t][0] / (double) nT[t][0])).append(", droite ").append(f3(nT[t][1] == 0 ? Double.NaN : okT[t][1] / (double) nT[t][1])).append(", n=").append(nn).append(", reponse_inchangee=").append(f3(totT[t] == 0 ? Double.NaN : followT[t] / (double) totT[t])).append(")"); }
        sb.append(" | modele_constant_max=").append(f3(nExp == 0 ? Double.NaN : maj / (double) nExp)).append(" | recuperation_ppv_compose=").append(f3(donors.isEmpty() ? Double.NaN : nn1 / (double) donors.size())).append(" prof2=").append(f3(donors2.isEmpty() ? Double.NaN : nn2 / (double) donors2.size()));
        sb.append(" | decodabilite_sonde_unites_sur_composes=").append(f3(dec)).append(" | predicteur_cos(compose,unite_meme_f)=").append(f3(nPred == 0 ? Double.NaN : cosPredC / nPred)).append(" reference_cos(autre_f,unite)=").append(f3(nPred == 0 ? Double.NaN : cosPredO / nPred));
        sb.append(" | lexique=").append(lexE.size()).append(" donneurs=").append(donors.size()); return sb.toString(); }
}
