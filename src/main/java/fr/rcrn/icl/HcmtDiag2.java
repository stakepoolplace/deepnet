package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — diagnostics HCMT de la directive « HCMT pilote 1, apprentissage conjoint et identification des transformations » (2026-12-07 soir).
 * - {@link #repDiag} (§2) : représentations reçues par TREE — identité d'une unité dans plusieurs contextes, interchangeabilité des synonymes,
 *   sensibilité aux propriétés fonctionnelles (sondes), contamination par l'unité voisine, stabilité après composition, compatibilité TREE ↔ niveau
 *   (une sonde entraînée sur les unités lit-elle la fonction composée dans la sortie de TREE ?).
 * - {@link #gradAudit} (§3) : gradients par type de tâche (normes, cosinus entre types, référence intra-type = bruit d'échantillonnage) par groupe de paramètres partagés.
 * - {@link #p6Diag} (§4) : frontières découvertes contre vraies frontières sur ASSOC ; oracle des frontières à l'évaluation ; fusion/scission clé–valeur ;
 *   exactitude selon la distance (en unités) entre la requête et la paire ; transplantation inter-contextes de l'unité requête (stabilité de l'identité).
 * Tous les indices privilégiés (wordIds, unitEnds) ne servent qu'à la mesure, jamais au modèle.
 */
public final class HcmtDiag2 {
    static String f3(double x) { return Hcmt.f3(x); }

    /** unités vraies d'un épisode : [début, fin) en positions de jetons, mot (−1 sinon). */
    record Unit(int a, int b, int wid) { }
    static List<Unit> units(HcmtWorld.Episode e, boolean[] ends, int from) { List<Unit> u = new ArrayList<>(); int st = 0;
        for (int t = 0; t < ends.length; t++) if (ends[t] || t == ends.length - 1) { int a = from + st, b = from + t + 1; int wid = e.wordIds[a] >= 0 && e.wordIds[b - 1] == e.wordIds[a] && e.unitEnds[b - 1] == 1 && (a == 0 || e.unitEnds[a - 1] == 1) ? e.wordIds[a] : -1; u.add(new Unit(a, b, wid)); st = t + 1; } return u; }

    /** vecteurs d'entrée de TREE (une ligne par unité du niveau 1) pour un modèle hiérarchique à un niveau. */
    static Mat tvecs(Hcmt m, Hcmt.In x) { Tape.reset(); Hcmt.R R = m.fwd(x, null, null); Hcmt.Level.Out o = R.outs.get(0); if (o.T != null) return o.T; return m.lv[0].treeInput(o, "E"); }

    static int compose(HcmtWorld w, int f, int g) { int s = Math.floorMod(w.fs[g] * w.fs[f], HcmtWorld.NS), b = Math.floorMod(w.fs[g] * w.fb[f] + w.fb[g], HcmtWorld.NS);
        for (int h = 0; h < HcmtWorld.NF; h++) if (w.fs[h] == s && w.fb[h] == b) return h; return -1; }

    static double probeAcc(List<double[]> xs, List<Integer> ys, List<double[]> xt, List<Integer> yt, int K) { if (xs.isEmpty() || xt.isEmpty()) return Double.NaN; double[][] W = HcmtRun.softmaxFit(xs, ys, K); int ok = 0; for (int i = 0; i < xt.size(); i++) if (HcmtRun.argmaxLin(W, xt.get(i)) == yt.get(i)) ok++; return ok / (double) xt.size(); }

    /** §2 — diagnostic des représentations locales/contextualisées (COMP, VAL). */
    static String repDiag(Hcmt m, HcmtWorld w, int N, long seed) { if (m.cfg.flat || m.cfg.levels != 1) return "REPDIAG non applicable (plat ou plusieurs niveaux)";
        Random r = new Random(seed); Map<Integer, List<double[]>> byWord = new HashMap<>(); List<double[]> X = new ArrayList<>(); List<Integer> Yf = new ArrayList<>(), Ys = new ArrayList<>(), Yb = new ArrayList<>(), Yw = new ArrayList<>();
        double contN = 0, contS = 0; int nc = 0; double synC = 0; int ns = 0; List<double[]> compX = new ArrayList<>(); List<Integer> compY = new ArrayList<>(); double compSyn = 0; int ncs = 0;
        for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(e); Mat T = tvecs(m, x); List<Unit> us = units(e, x.ends, x.from); if (us.size() != T.r) continue;
            for (int j = 0; j < us.size(); j++) { Unit u = us.get(j); if (u.wid < 0) continue; double[] v = T.copyOfRow(j); byWord.computeIfAbsent(u.wid, k -> new ArrayList<>()).add(v); int f = w.wordF[u.wid]; X.add(v); Yf.add(f); Ys.add(w.fs[f] == 1 ? 0 : 1); Yb.add(w.fb[f]); Yw.add(u.wid); }
            // contamination : changer l'unité voisine (j−1) vs changer l'unité elle-même (j) ; interchangeabilité : remplacer j par son synonyme
            for (int j = 2; j < us.size(); j++) { Unit u = us.get(j), p = us.get(j - 1); if (u.wid < 0 || p.wid < 0) continue; int fo; do fo = r.nextInt(HcmtWorld.NW); while (w.wordF[fo] == w.wordF[p.wid]);
                int so; do so = r.nextInt(HcmtWorld.NW); while (w.wordF[so] == w.wordF[u.wid]);
                Mat Tn = tvecs(m, HcmtRun.swapWord(w, e, p.a, fo)), Ts = tvecs(m, HcmtRun.swapWord(w, e, u.a, so)); if (Tn.r != T.r || Ts.r != T.r) break;
                contN += 1 - HcmtRun.cos(T.copyOfRow(j), Tn.copyOfRow(j)); contS += 1 - HcmtRun.cos(T.copyOfRow(j), Ts.copyOfRow(j)); nc++;
                int f = w.wordF[u.wid]; if (w.fWords[f].length > 1) { int syn = w.fWords[f][0] == u.wid ? w.fWords[f][1] : w.fWords[f][0]; Mat Tsy = tvecs(m, HcmtRun.swapWord(w, e, u.a, syn)); if (Tsy.r == T.r) { synC += HcmtRun.cos(T.copyOfRow(j), Tsy.copyOfRow(j)); ns++;
                    // stabilité après composition : TREE(p, u) contre TREE(p, synonyme de u)
                    Tape.reset(); Mat c1 = m.lv[0].tree.comp(Ops.constant(new double[][] { T.copyOfRow(j - 1) }), Ops.constant(new double[][] { T.copyOfRow(j) })); Mat c2 = m.lv[0].tree.comp(Ops.constant(new double[][] { T.copyOfRow(j - 1) }), Ops.constant(new double[][] { Tsy.copyOfRow(j) }));
                    compSyn += HcmtRun.cos(c1.copyOfRow(0), c2.copyOfRow(0)); ncs++; } }
                break; }
            // compatibilité TREE ↔ niveau : sorties de TREE sur paires consécutives, étiquetées par la fonction composée
            for (int j = 1; j + 1 < us.size() + 1 && j < us.size(); j++) { Unit a = us.get(j - 1), b = us.get(j); if (a.wid < 0 || b.wid < 0) continue; Tape.reset();
                Mat c = m.lv[0].tree.comp(Ops.constant(new double[][] { T.copyOfRow(j - 1) }), Ops.constant(new double[][] { T.copyOfRow(j) })); compX.add(c.copyOfRow(0)); compY.add(compose(w, w.wordF[a.wid], w.wordF[b.wid])); } }
        // identité multi-contextes : cosinus moyen même mot / synonymes / autres fonctions
        double same = 0, syn = 0, diff = 0; int n1 = 0, n2 = 0, n3 = 0; Random q = new Random(seed + 1); List<Integer> ws = new ArrayList<>(byWord.keySet());
        for (int it = 0; it < 4000 && ws.size() > 1; it++) { int a = ws.get(q.nextInt(ws.size())), b = ws.get(q.nextInt(ws.size())); List<double[]> la = byWord.get(a), lb = byWord.get(b); double[] va = la.get(q.nextInt(la.size())), vb = lb.get(q.nextInt(lb.size())); if (va == vb) continue; double c = HcmtRun.cos(va, vb);
            if (a == b) { same += c; n1++; } else if (w.wordF[a] == w.wordF[b]) { syn += c; n2++; } else { diff += c; n3++; } }
        int h = X.size() / 2; double pf = probeAcc(X.subList(0, h), Yf.subList(0, h), X.subList(h, X.size()), Yf.subList(h, X.size()), HcmtWorld.NF), psl = probeAcc(X.subList(0, h), Ys.subList(0, h), X.subList(h, X.size()), Ys.subList(h, X.size()), 2), pb = probeAcc(X.subList(0, h), Yb.subList(0, h), X.subList(h, X.size()), Yb.subList(h, X.size()), HcmtWorld.NS);
        // sonde entraînée sur les unités (toutes) appliquée aux sorties de TREE ; sonde entraînée sur les sorties de TREE (moitié/moitié)
        double cross = probeAcc(X, Yf, compX, compY, HcmtWorld.NF); int hc = compX.size() / 2; double own = probeAcc(compX.subList(0, hc), compY.subList(0, hc), compX.subList(hc, compX.size()), compY.subList(hc, compY.size()), HcmtWorld.NF);
        return "REPDIAG treeIn=" + m.cfg.treeIn + " local=" + m.cfg.localUnits + " | cos_meme_mot=" + f3(n1 == 0 ? Double.NaN : same / n1) + " cos_synonymes=" + f3(n2 == 0 ? Double.NaN : syn / n2) + " cos_autres=" + f3(n3 == 0 ? Double.NaN : diff / n3)
            + " | sonde_fid=" + f3(pf) + " sonde_pente=" + f3(psl) + " sonde_decalage=" + f3(pb) + " | contamination_voisin=" + f3(nc == 0 ? Double.NaN : contN / nc) + " changement_propre=" + f3(nc == 0 ? Double.NaN : contS / nc)
            + " cos_substitution_synonyme_meme_position=" + f3(ns == 0 ? Double.NaN : synC / ns) + " | composition: cos_TREE_synonyme=" + f3(ncs == 0 ? Double.NaN : compSyn / ncs) + " sonde_unites_sur_TREE=" + f3(cross) + " sonde_TREE_sur_TREE=" + f3(own) + " n=" + X.size(); }

    /** §3 — audit des gradients par type (épisodes TRAIN) : normes et cosinus entre types, par groupe de paramètres ; référence « même type » (deux lots indépendants). */
    static String gradAudit(Hcmt m, HcmtWorld w, Random r, int per, String[] groups) { String[] K = HcmtWorld.KINDS; StringBuilder sb = new StringBuilder("GRADAUDIT");
        Map<String, double[][]> g = new LinkedHashMap<>(); for (String gp : groups) g.put(gp, new double[K.length + 1][]);
        List<List<Hcmt.In>> lots = new ArrayList<>(); for (String k : K) { List<Hcmt.In> l = new ArrayList<>(); for (int i = 0; i < per; i++) l.add(HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN, k))); lots.add(l); }
        List<Hcmt.In> bis = new ArrayList<>(); for (int i = 0; i < per; i++) bis.add(HcmtRun.toIn(w.gen(r, HcmtWorld.Split.TRAIN, K[0])));
        for (String gp : groups) { double[][] v = g.get(gp); for (int k = 0; k < K.length; k++) v[k] = m.gradVec(lots.get(k), gp); v[K.length] = m.gradVec(bis, gp); if (v[0].length == 0) continue;
            sb.append(" | ").append(gp.isEmpty() ? "tous" : gp).append(" normes"); for (int k = 0; k < K.length; k++) sb.append(" ").append(K[k]).append("=").append(String.format(Locale.ROOT, "%.3g", norm(v[k])));
            sb.append(" cos"); for (int a = 0; a < K.length; a++) for (int b = a + 1; b < K.length; b++) sb.append(" ").append(K[a].charAt(0)).append(K[a].length() > 6 ? "C" : "").append("/").append(K[b].charAt(0)).append(K[b].length() > 6 ? "C" : "").append("=").append(f3(HcmtRun.cos(v[a], v[b])));
            sb.append(" ref_meme_type(COMP)=").append(f3(HcmtRun.cos(v[0], v[K.length]))); }
        return sb.toString(); }
    static double norm(double[] v) { double s = 0; for (double x : v) s += x * x; return Math.sqrt(s); }

    /** §4 — diagnostic des frontières découvertes sur ASSOC (split VAL). */
    static String p6Diag(Hcmt m, HcmtWorld w, int N, long seed) { if (m.cfg.flat) return "P6DIAG non applicable (plat)";
        Random r = new Random(seed); int tp = 0, fp = 0, fn = 0, ok = 0, okOr = 0, n = 0, fused = 0, split = 0, okFused = 0, okSplit = 0, okClean = 0, nClean = 0; int[] dn = new int[12], dok = new int[12]; int trN = 0, trOk = 0, trBase = 0, nFound = 0;
        Map<Integer, double[]> lastKeyE = new HashMap<>();
        for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.ASSOC); Hcmt.In x = HcmtRun.toIn(e); Tape.reset(); Hcmt.R R = m.fwd(x, null, null); boolean[] de = R.ends1; int mm = x.ends.length;
            for (int t = 0; t < mm - 1; t++) { if (de[t] && x.ends[t]) tp++; else if (de[t]) fp++; else if (x.ends[t]) fn++; }
            int pred = argmax(R.ans); boolean good = pred == e.answer; n++; if (good) ok++;
            Hcmt.Interv or = new Hcmt.Interv(); or.forceEnds1 = x.ends.clone(); if (m.predictAns(x, or) == e.answer) okOr++;
            // paire interrogée : mot requête (dernier mot), même fid plus tôt (clé), valeur = mot suivant
            List<Unit> tu = units(e, x.ends, x.from); int qj = tu.size() - 1; Unit qu = qj >= 0 ? tu.get(qj) : null; if (qu == null || qu.wid < 0) continue; int kf = w.wordF[qu.wid]; int kj = -1; for (int j = 0; j < qj; j++) if (tu.get(j).wid >= 0 && w.wordF[tu.get(j).wid] == kf && (j == 0 || tu.get(j - 1).wid < 0) && j + 1 < qj && tu.get(j + 1).wid >= 0) { kj = j; break; } if (kj < 0) continue; nFound++;
            Unit ku = tu.get(kj), vu = tu.get(kj + 1); int sk = slotOf(de, ku.b - 1 - x.from), sv = slotOf(de, vu.b - 1 - x.from), skStart = slotOf(de, ku.a - x.from);
            boolean sp = slotOf(de, ku.a - x.from) != sk || slotOf(de, vu.a - x.from) != sv; if (sk == sv) { fused++; if (good) okFused++; } else if (sp) { split++; if (good) okSplit++; } else { nClean++; if (good) okClean++; }
            int dist = Math.min(dn.length - 1, qj - kj); dn[dist]++; if (good) dok[dist]++;
            // transplantation inter-contextes : E de l'unité requête remplacé par l'E d'une occurrence du même mot dans un autre épisode (si unité requête bien découpée)
            int sq = slotOf(de, qu.b - 1 - x.from); boolean clean = slotOf(de, qu.a - x.from) == sq && (qu.a - x.from == 0 || de[qu.a - x.from - 1]); Hcmt.Level.Out o = R.outs.get(0);
            if (clean) { double[] prev = lastKeyE.get(qu.wid); if (prev != null) { Hcmt.Interv tv = new Hcmt.Interv(); tv.ovLevel = 0; tv.ovIdx = sq; tv.ovRow = Ops.constant(new double[][] { prev }); trN++; if (good) trBase++; if (m.predictAns(x, tv) == e.answer) trOk++; } lastKeyE.put(qu.wid, o.E.copyOfRow(sq)); } }
        StringBuilder d = new StringBuilder(); for (int k = 1; k < dn.length; k++) if (dn[k] > 0) d.append(" d").append(k).append("=").append(f3(dok[k] / (double) dn[k])).append("(").append(dn[k]).append(")");
        return "P6DIAG frontieres precision=" + f3(tp / (double) Math.max(1, tp + fp)) + " rappel=" + f3(tp / (double) Math.max(1, tp + fn)) + " | exact=" + f3(ok / (double) n) + " oracle_frontieres_test=" + f3(okOr / (double) n)
            + " | cle_valeur (n=" + nFound + ") fusionnees=" + f3(fused / (double) Math.max(1, nFound)) + "(exact " + f3(fused == 0 ? Double.NaN : okFused / (double) fused) + ") scindees=" + f3(split / (double) Math.max(1, nFound)) + "(exact " + f3(split == 0 ? Double.NaN : okSplit / (double) split) + ") propres=" + f3(nClean / (double) Math.max(1, nFound)) + "(exact " + f3(nClean == 0 ? Double.NaN : okClean / (double) nClean) + ")"
            + " | exact_par_distance_unites" + d + " | transplantation_requete n=" + trN + " exact_avant=" + f3(trN == 0 ? Double.NaN : trBase / (double) trN) + " apres=" + f3(trN == 0 ? Double.NaN : trOk / (double) trN); }
    static int slotOf(boolean[] ends, int i) { int s = 0; for (int t = 0; t < i && t < ends.length; t++) if (ends[t]) s++; return s; }
    static int argmax(Mat a) { int b = 0; for (int j = 1; j < a.c; j++) if (a.get(0, j) > a.get(0, b)) b = j; return b; }
}
