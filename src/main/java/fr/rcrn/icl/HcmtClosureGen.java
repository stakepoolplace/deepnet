package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;

/**
 * CLOSURE-GEN (directive « Fermeture compositionnelle confirmée… », §6 ; PREPARATION_V21_CLOSUREGEN.md) : un composé TREE, produit EN AMONT par le TREE du modèle
 * à partir d'unités d'un autre épisode (COMP), est-il consommé comme une unité ordinaire par d'AUTRES mécanismes ?
 *  - consommateur CTX (attention conceptuelle / contextualisation) : remplacement de la sonde p ou d'un candidat ;
 *  - consommateur ASSOC (récupération associative) : remplacement de la requête kq ou de la valeur de la paire interrogée ;
 *  - prédicteur conceptuel (si présent) : Pred_k après le composé contre après l'unité élémentaire de même fonction.
 * Site d'injection COMMUN aux unités élémentaires et aux composés : ligne E de l'unité au niveau 0 (Interv.ovLevel/ovIdx/ovRow).
 * TREE est neutralisé dans le chemin de réponse (Interv.noTree) ; la tâche de référence est mesurée avec et sans cette neutralisation.
 * Ne comptent que les substitutions DISCRIMINANTES : la réponse attendue avec h diffère de la réponse d'origine, et (pour le constituant / le permuté) de la leur.
 * Contrôles : unité élémentaire équivalente, composé correct, composé incorrect (autre fonction), constituant seul, composé permuté, vecteur aléatoire,
 * site non pertinent (distracteur ASSOC : la réponse ne doit pas changer). Les identités (fonctions) ne servent qu'à la mesure.
 */
public final class HcmtClosureGen {
    static String f3(double x) { return Hcmt.f3(x); }
    record Donor(double[] ab, double[] ba, double[] a, int h, int hp, int f) { }
    /** structure d'un épisode CTX/ASSOC en unités vraies. */
    static final class S { int[] fid; int probe = -1; List<Integer> cands = new ArrayList<>(); List<int[]> pairs = new ArrayList<>(); List<Integer> distr = new ArrayList<>(); int query = -1; int ctx = -1; }
    static S parse(HcmtWorld w, HcmtWorld.Episode e, Hcmt.In x) {
        List<HcmtDiag2.Unit> us = HcmtDiag2.units(e, x.ends, x.from); S s = new S(); s.fid = new int[us.size()]; s.ctx = e.context;
        List<Integer> grp = new ArrayList<>(); boolean afterSep = false;
        for (int j = 0; j < us.size(); j++) { int wid = HcmtClosure.wordOf(e, us.get(j)); s.fid[j] = wid < 0 ? -1 : w.wordF[wid]; boolean sep = wid < 0 && e.tokens[us.get(j).a()] == HcmtWorld.SEP;
            if (e.kind.equals(HcmtWorld.CTX)) { if (wid >= 0) { if (!afterSep && s.probe < 0) s.probe = j; else if (afterSep) s.cands.add(j); } if (sep) afterSep = true; }
            else if (e.kind.equals(HcmtWorld.ASSOC)) { if (wid >= 0) grp.add(j); if (sep) { if (grp.size() == 2) s.pairs.add(new int[] { grp.get(0), grp.get(1) }); else if (grp.size() == 1) s.distr.add(grp.get(0)); grp.clear(); } } }
        if (e.kind.equals(HcmtWorld.ASSOC) && grp.size() == 1) s.query = grp.get(0);
        return s; }
    /** oracle symbolique ; −1 si indéfini (aucun ou plusieurs candidats, clé absente). */
    static int oracle(HcmtWorld w, String kind, S s, int[] f) {
        if (kind.equals(HcmtWorld.CTX)) { int ans = -1, n = 0; for (int j : s.cands) if (w.attr[f[j]][s.ctx] == w.attr[f[s.probe]][s.ctx]) { ans = f[j]; n++; } return n == 1 ? ans : -1; }
        int ans = -1, n = 0; for (int[] p : s.pairs) if (f[p[0]] == f[s.query]) { ans = f[p[1]]; n++; } return n == 1 ? ans : -1; }
    static int qpair(S s) { for (int[] p : s.pairs) if (s.fid[p[0]] == s.fid[s.query]) return p[1]; return -1; }

    public static String run(Hcmt m, HcmtWorld w, int N, long seed, boolean noTree) { return run(m, w, N, seed, noTree, null); }
    /** lexFrom : types d'épisodes servant à construire le lexique élémentaire (null = COMP, CTX, ASSOC). Avec lexFrom = {COMP}, la condition « élémentaire » mesure le PARTAGE de représentation entre tâches (J0). */
    public static String run(Hcmt m, HcmtWorld w, int N, long seed, boolean noTree, String[] lexFrom) {
        if (m.cfg.flat || m.cfg.levels != 1 || !m.cfg.treeAns || !m.cfg.treeIn.equals("E")) return "CLOSUREGEN non applicable (plat, plusieurs niveaux, sans TREE ou entrée de TREE ≠ E)";
        Random r = new Random(seed); Hcmt.Level L = m.lv[0];
        // lexique E (élémentaire, site commun) sur TRAIN de tous types ; donneurs composés sur VAL COMP
        Map<Integer, double[]> lexE = new HashMap<>(); Map<Integer, Integer> cnt = new HashMap<>();
        for (int i = 0; i < N; i++) for (String k : lexFrom != null ? lexFrom : new String[] { HcmtWorld.COMP, HcmtWorld.CTX, HcmtWorld.ASSOC }) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.TRAIN, k); Hcmt.In x = HcmtRun.toIn(e); List<HcmtDiag2.Unit> us = HcmtDiag2.units(e, x.ends, x.from); Tape.reset(); Hcmt.Level.Out o = m.fwd(x, null, null).outs.get(0); if (o.J != us.size()) continue;
            for (int j = 0; j < o.J; j++) { int wid = HcmtClosure.wordOf(e, us.get(j)); if (wid < 0) continue; lexE.merge(wid, o.E.copyOfRow(j), (p, q) -> { for (int d = 0; d < p.length; d++) p[d] += q[d]; return p; }); cnt.merge(wid, 1, Integer::sum); } }
        for (Map.Entry<Integer, double[]> en : lexE.entrySet()) { double c = cnt.get(en.getKey()); for (int d = 0; d < en.getValue().length; d++) en.getValue()[d] /= c; }
        Map<Integer, List<Integer>> wordsOfF = new HashMap<>(); for (int wid : lexE.keySet()) wordsOfF.computeIfAbsent(w.wordF[wid], z -> new ArrayList<>()).add(wid);
        List<Donor> donors = new ArrayList<>();
        for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP); Hcmt.In x = HcmtRun.toIn(e); int[] f = HcmtClosure.fids(w, e, x); if (f == null) continue; Tape.reset(); Hcmt.Level.Out o = m.fwd(x, null, null).outs.get(0); if (o.J != f.length) continue;
            List<Integer> js = new ArrayList<>(); for (int q = 0; q + 1 < o.J; q++) if (f[q] >= 0 && f[q + 1] >= 0) js.add(q); if (js.isEmpty()) continue; int j = js.get(r.nextInt(js.size()));
            double[] a = HcmtClosure.tin(m, o, j), b = HcmtClosure.tin(m, o, j + 1); Tape.reset(); double[] ab = L.tree.comp(HcmtClosure.row(a), HcmtClosure.row(b)).copyOfRow(0), ba = L.tree.comp(HcmtClosure.row(b), HcmtClosure.row(a)).copyOfRow(0); Tape.reset();
            donors.add(new Donor(ab, ba, a, HcmtDiag2.compose(w, f[j], f[j + 1]), HcmtDiag2.compose(w, f[j + 1], f[j]), f[j])); }
        StringBuilder sb = new StringBuilder("CLOSUREGEN noTree=" + noTree + " lexique_de=" + (lexFrom == null ? "COMP,CTX,ASSOC" : String.join(",", lexFrom)) + " donneurs=" + donors.size() + " lexique=" + lexE.size());
        Hcmt.Interv base = new Hcmt.Interv(); base.noTree = noTree; boolean hasPred = m.cfg.wConcept > 0;
        String[] kinds = { "elementaire", "compose", "compose_incorrect", "constituant", "permute", "aleatoire" };
        for (String kind : new String[] { HcmtWorld.CTX, HcmtWorld.ASSOC }) for (String site : kind.equals(HcmtWorld.CTX) ? new String[] { "sonde", "candidat" } : new String[] { "requete", "valeur", "distracteur" }) {
            int[] ok = new int[kinds.length], n = new int[kinds.length], same = new int[kinds.length]; int clean = 0, cleanOk = 0, cleanTree = 0, coh = 0, cohN = 0; double cP = 0, cO = 0; int nP = 0;
            for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, kind); Hcmt.In x = HcmtRun.toIn(e); S s = parse(w, e, x); Tape.reset(); Hcmt.R R0 = m.fwd(x, null, base); int a0 = HcmtClosure.argmax(R0.ans); if (R0.outs.get(0).J != s.fid.length) continue;
                int o0 = oracle(w, kind, s, s.fid); cohN++; if (o0 == e.answer) coh++; clean++; if (a0 == e.answer) cleanOk++; Tape.reset(); if (m.predictAns(x, null) == e.answer) cleanTree++;
                int k; if (site.equals("sonde")) k = s.probe; else if (site.equals("candidat")) k = s.cands.isEmpty() ? -1 : s.cands.get(r.nextInt(s.cands.size())); else if (site.equals("requete")) k = s.query; else if (site.equals("valeur")) k = qpair(s); else k = s.distr.isEmpty() ? -1 : s.distr.get(r.nextInt(s.distr.size()));
                if (k < 0 || donors.isEmpty()) continue;
                // donneur : composé dont la fonction h rend la substitution discriminante (réponse attendue définie et ≠ d'origine) ; pour le distracteur : toute fonction (réponse attendue inchangée)
                Donor d = null; int yh = -1; for (int t = 0; t < 60; t++) { Donor c = donors.get(r.nextInt(donors.size())); if (!wordsOfF.containsKey(c.h())) continue; int[] g = s.fid.clone(); g[k] = c.h(); int y = oracle(w, kind, s, g); if (site.equals("distracteur") ? y == o0 : (y >= 0 && y != o0)) { d = c; yh = y; break; } }
                if (d == null) continue;
                for (int t = 0; t < kinds.length; t++) { double[] V; int hv; // hv = fonction portée par V ; on évalue contre la réponse attendue avec h (yh)
                    switch (kinds[t]) { case "elementaire" -> { List<Integer> ws = wordsOfF.get(d.h()); V = lexE.get(ws.get(r.nextInt(ws.size()))).clone(); hv = d.h(); }
                        case "compose" -> { V = d.ab().clone(); hv = d.h(); }
                        case "compose_incorrect" -> { Donor o2 = null; for (int u = 0; u < 60; u++) { Donor c = donors.get(r.nextInt(donors.size())); int[] g = s.fid.clone(); g[k] = c.h(); if (c.h() != d.h() && oracle(w, kind, s, g) != yh) { o2 = c; break; } } if (o2 == null) continue; V = o2.ab().clone(); hv = o2.h(); }
                        case "constituant" -> { int[] g = s.fid.clone(); g[k] = d.f(); if (oracle(w, kind, s, g) == yh) continue; V = d.a().clone(); hv = d.f(); }
                        case "permute" -> { int[] g = s.fid.clone(); g[k] = d.hp(); if (d.hp() == d.h() || oracle(w, kind, s, g) == yh) continue; V = d.ba().clone(); hv = d.hp(); }
                        default -> { double[] ek = R0.outs.get(0).E.copyOfRow(k); V = new double[ek.length]; double nr = HcmtClosure.norm(ek); for (int q = 0; q < V.length; q++) V[q] = r.nextGaussian(); double sc = nr / HcmtClosure.norm(V); for (int q = 0; q < V.length; q++) V[q] *= sc; hv = -1; } }
                    Hcmt.Interv iv = new Hcmt.Interv(); iv.noTree = noTree; iv.ovLevel = 0; iv.ovIdx = k; iv.ovRow = HcmtClosure.row(V); Tape.reset(); Hcmt.R R1 = m.fwd(x, null, iv); int a1 = HcmtClosure.argmax(R1.ans);
                    n[t]++; if (a1 == yh) ok[t]++; if (a1 == a0) same[t]++;
                    if (hasPred && t == 1 && k + 1 < R1.outs.get(0).J) { List<Integer> ws = wordsOfF.get(d.h()); int other; do other = r.nextInt(HcmtWorld.NW); while (w.wordF[other] == d.h() || !lexE.containsKey(other));
                        Hcmt.Interv iu = new Hcmt.Interv(); iu.noTree = noTree; iu.ovLevel = 0; iu.ovIdx = k; iu.ovRow = HcmtClosure.row(lexE.get(ws.get(0))); Tape.reset(); double[] pu = m.fwd(x, null, iu).outs.get(0).Pred.copyOfRow(k);
                        Hcmt.Interv io = new Hcmt.Interv(); io.noTree = noTree; io.ovLevel = 0; io.ovIdx = k; io.ovRow = HcmtClosure.row(lexE.get(other)); Tape.reset(); double[] po = m.fwd(x, null, io).outs.get(0).Pred.copyOfRow(k);
                        cP += HcmtRun.cos(R1.outs.get(0).Pred.copyOfRow(k), pu); cO += HcmtRun.cos(po, pu); nP++; } } }
            sb.append(" || ").append(kind).append("/").append(site).append(" : oracle_coherent=").append(coh).append("/").append(cohN).append(" tache_ref=").append(f3(clean == 0 ? Double.NaN : cleanOk / (double) clean)).append(" (avec_TREE ").append(f3(clean == 0 ? Double.NaN : cleanTree / (double) clean)).append(")");
            for (int t = 0; t < kinds.length; t++) sb.append(" ").append(kinds[t]).append("=").append(f3(n[t] == 0 ? Double.NaN : ok[t] / (double) n[t])).append("(n=").append(n[t]).append(",inchangee=").append(f3(n[t] == 0 ? Double.NaN : same[t] / (double) n[t])).append(")");
            if (nP > 0) sb.append(" predicteur_cos(compose,elem)=").append(f3(cP / nP)).append(" ref(autre,elem)=").append(f3(cO / nP)); }
        Tape.reset(); return sb.toString(); }
}
