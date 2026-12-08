package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — MLC-01 : générateur d'épisodes de méta-apprentissage de la composition (inspiré de Lake & Baroni 2023 ; adaptation, non reproduction).
 * Épisode = jeu d'exemples d'étude (mots primitifs → couleurs ; mots-fonctions → opérations) + une requête portant sur une combinaison inédite dans l'épisode.
 * Les associations varient entre épisodes : noms des mots, couleurs, ET règles (opérations tirées d'une bibliothèque ; familles d'opérations jamais vues pendant le méta-entraînement pour le test).
 * Identifiabilité vérifiée par énumération de toutes les affectations d'opérations cohérentes avec l'étude ; épisodes ambigus rejetés (non évaluables). Référence symbolique exacte non fournie aux modèles.
 * Pool d'expériences organisé de 5 manières (D0–D4) à contenu identique : mélange, difficulté croissante, répétition avec variation, comparaison de paires minimales, épisodique à compositions inédites.
 */
public final class MlcWorld {
    // ---- vocabulaire ----
    static final int PAD = 0, BOS = 1, SEP = 2, ARROW = 3, QRY = 4, LP = 5, RP = 6, EOS = 7, P0 = 8, NP = 8, F0 = 16, NF = 6, C0 = 22, NC = 6, VOC = 28;
    // ---- opérations : id, arité ----
    static final String[] OPN = { "R2", "R3", "SWAP", "XYX", "XXY", "CAT", "REVU", "ALT", "RCAT" };
    static final int[] ARITY = { 1, 1, 2, 2, 2, 2, 1, 2, 2 };
    static final int[] TRAIN_OPS = { 0, 1, 2, 3, 4, 5 }, LVL1_OPS = { 0, 1, 2 }, HELD_OPS = { 6, 7, 8 };
    static List<Integer> apply(int op, List<Integer> x, List<Integer> y) {
        List<Integer> o = new ArrayList<>();
        switch (op) {
            case 0: o.addAll(x); o.addAll(x); break; case 1: o.addAll(x); o.addAll(x); o.addAll(x); break;
            case 2: o.addAll(y); o.addAll(x); break; case 3: o.addAll(x); o.addAll(y); o.addAll(x); break; case 4: o.addAll(x); o.addAll(x); o.addAll(y); break; case 5: o.addAll(x); o.addAll(y); break;
            case 6: for (int i = x.size() - 1; i >= 0; i--) o.add(x.get(i)); break; case 7: o.addAll(x); o.addAll(y); o.addAll(x); o.addAll(y); break;
            default: for (int i = y.size() - 1; i >= 0; i--) o.add(y.get(i)); for (int i = x.size() - 1; i >= 0; i--) o.add(x.get(i)); }
        return o; }

    /** Arbre de phrase : feuille (mot primitif) ou application. */
    static final class Node { int prim = -1; int fw = -1; Node a, b; int depth() { return prim >= 0 ? 0 : 1 + Math.max(a.depth(), b == null ? 0 : b.depth()); }
        void tokens(List<Integer> t, boolean top) { if (prim >= 0) { t.add(P0 + prim); return; } if (!top) t.add(LP); a.tokens(t, false); t.add(F0 + fw); if (b != null) b.tokens(t, false); if (!top) t.add(RP); }
        String key() { List<Integer> t = new ArrayList<>(); tokens(t, true); return t.toString(); } }
    static final class Episode { int[] primColor = new int[NP]; int[] fwOp = new int[NF]; List<Node> support = new ArrayList<>(); List<List<Integer>> supportOut = new ArrayList<>(); Node query; List<Integer> answer; int family, depth, structure; boolean ambiguous; String kind;
        int[] tokens(boolean withSupport) { List<Integer> t = new ArrayList<>(); t.add(BOS); if (withSupport) for (int i = 0; i < support.size(); i++) { support.get(i).tokens(t, true); t.add(ARROW); t.addAll(supportOut.get(i)); t.add(SEP); } t.add(QRY); query.tokens(t, true); t.add(ARROW); int[] a = new int[t.size()]; for (int i = 0; i < a.length; i++) a[i] = t.get(i); return a; } }

    static List<Integer> eval(Node n, int[] primColor, int[] fwOp) { if (n.prim >= 0) return new ArrayList<>(List.of(C0 + primColor[n.prim])); List<Integer> x = eval(n.a, primColor, fwOp); if (x == null) return null; List<Integer> y = null; if (n.b != null) { y = eval(n.b, primColor, fwOp); if (y == null) return null; } int op = fwOp[n.fw]; if ((ARITY[op] == 2) != (n.b != null)) return null; return apply(op, x, y); }
    static Node leaf(int p) { Node n = new Node(); n.prim = p; return n; }
    static Node app(int f, Node a, Node b) { Node n = new Node(); n.fw = f; n.a = a; n.b = b; return n; }
    /** arbre aléatoire de profondeur exacte d avec les mots-fonctions utilisés (arité imposée par fwOp). */
    static Node tree(Random r, int d, int[] prims, int[] fws, int[] fwOp) { if (d == 0) return leaf(prims[r.nextInt(prims.length)]); int f = fws[r.nextInt(fws.length)]; boolean bin = ARITY[fwOp[f]] == 2; int da = r.nextInt(d), db = r.nextInt(d); if (r.nextBoolean()) da = d - 1; else db = d - 1; if (!bin) da = d - 1; return app(f, tree(r, da, prims, fws, fwOp), bin ? tree(r, db, prims, fws, fwOp) : null); }
    static void collect(Node n, Set<Integer> fws) { if (n.prim >= 0) return; fws.add(n.fw); collect(n.a, fws); if (n.b != null) collect(n.b, fws); }

    /** Vrai si toutes les affectations d'opérations (aux mots-fonctions utilisés), cohérentes avec l'étude, donnent la même réponse à la requête (et il en existe au moins une). */
    static boolean identifiable(Episode e, int[] lib, int[] usedFw) {
        int nf = usedFw.length; int L = lib.length; int total = 1; for (int i = 0; i < nf; i++) total *= L; List<Integer> ans = null; int nCons = 0; int[] op = e.fwOp.clone();
        for (int code = 0; code < total; code++) { int c = code; for (int i = 0; i < nf; i++) { op[usedFw[i]] = lib[c % L]; c /= L; } boolean ok = true;
            for (int i = 0; i < e.support.size() && ok; i++) if (!e.supportOut.get(i).equals(eval(e.support.get(i), e.primColor, op))) ok = false;
            if (!ok) continue; List<Integer> a = eval(e.query, e.primColor, op); if (a == null) continue; nCons++; if (ans == null) ans = a; else if (!ans.equals(a)) return false; }
        return nCons >= 1; }

    /** kind : 0 = NEW (profondeur ≤ 2), 1 = ELEM (une fonction, arguments inédits), 2 = DEEP (profondeur 3), 3 = FAM (opérations de familles réservées), 4 = COPY (la requête est un exemple d'étude). level : bibliothèque (1 : 3 opérations ; 2 : 6). */
    static Episode gen(Random r, int level, int kind, boolean composedSupport) {
        for (int tries = 0; tries < 200; tries++) { Episode e = new Episode(); e.kind = new String[] { "NEW", "ELEM", "DEEP", "FAM", "COPY" }[kind];
            int[] lib = kind == 3 ? HELD_OPS : level == 1 ? LVL1_OPS : TRAIN_OPS; if (kind == 3) { lib = new int[] { 6, 7, 8, 0, 2 }; }
            // mots primitifs : 4 parmi 8 avec couleurs distinctes
            List<Integer> pw = new ArrayList<>(); for (int i = 0; i < NP; i++) pw.add(i); Collections.shuffle(pw, r); int[] prims = { pw.get(0), pw.get(1), pw.get(2), pw.get(3) }; List<Integer> cl = new ArrayList<>(); for (int i = 0; i < NC; i++) cl.add(i); Collections.shuffle(cl, r); for (int i = 0; i < NP; i++) e.primColor[i] = -1; for (int i = 0; i < 4; i++) e.primColor[prims[i]] = cl.get(i);
            // mots-fonctions : 3 parmi 6 ; opérations distinctes ; pour FAM au moins deux opérations réservées
            List<Integer> fw = new ArrayList<>(); for (int i = 0; i < NF; i++) fw.add(i); Collections.shuffle(fw, r); int[] fws = { fw.get(0), fw.get(1), fw.get(2) }; List<Integer> ol = new ArrayList<>(); for (int o : lib) ol.add(o); Collections.shuffle(ol, r);
            if (kind == 3) { ol.clear(); List<Integer> h = new ArrayList<>(); for (int o : HELD_OPS) h.add(o); Collections.shuffle(h, r); ol.add(h.get(0)); ol.add(h.get(1)); ol.add(r.nextBoolean() ? 0 : 2); Collections.shuffle(ol, r); }
            for (int i = 0; i < NF; i++) e.fwOp[i] = 0; for (int i = 0; i < 3; i++) e.fwOp[fws[i]] = ol.get(i);
            // étude : toutes les primitives seules ; chaque fonction appliquée à 2 couples d'arguments différents (feuilles)
            for (int p : prims) { e.support.add(leaf(p)); e.supportOut.add(new ArrayList<>(List.of(C0 + e.primColor[p]))); }
            Set<String> seen = new HashSet<>(); for (Node s : e.support) seen.add(s.key());
            for (int f : fws) { int k = 0; while (k < 2) { Node n = ARITY[e.fwOp[f]] == 1 ? app(f, leaf(prims[r.nextInt(4)]), null) : app(f, leaf(prims[r.nextInt(4)]), leaf(prims[r.nextInt(4)])); if (n.b != null && n.a.prim == n.b.prim) continue; if (!seen.add(n.key())) continue; e.support.add(n); e.supportOut.add(eval(n, e.primColor, e.fwOp)); k++; } }
            if (composedSupport) { for (int c = 0; c < 2; c++) { Node n = tree(r, 2, prims, fws, e.fwOp); if (seen.add(n.key())) { e.support.add(n); e.supportOut.add(eval(n, e.primColor, e.fwOp)); } } }
            Collections.shuffle(e.support, r); // l'ordre est ensuite recalé avec les sorties
            // recalcul des sorties après mélange
            e.supportOut.clear(); for (Node s : e.support) e.supportOut.add(eval(s, e.primColor, e.fwOp));
            // requête
            Node q = null; if (kind == 4) q = e.support.get(r.nextInt(e.support.size()));
            else { int d = kind == 1 ? 1 : kind == 2 ? 3 : 1 + r.nextInt(2); for (int t = 0; t < 50; t++) { Node cand = tree(r, d, prims, fws, e.fwOp); if (cand.depth() != d) continue; if (seen.contains(cand.key())) continue; List<Integer> o = eval(cand, e.primColor, e.fwOp); if (o.size() > 24) continue; q = cand; break; } }
            if (q == null) continue; e.query = q; e.answer = eval(q, e.primColor, e.fwOp); e.depth = q.depth(); e.family = kind == 3 ? 1 : 0; Set<Integer> uf = new TreeSet<>(); for (Node s : e.support) collect(s, uf); collect(q, uf); int[] used = uf.stream().mapToInt(Integer::intValue).toArray();
            boolean sameFw = Arrays.equals(used, Arrays.stream(fws).sorted().toArray()) || used.length <= 3; if (!sameFw) continue; if (!identifiable(e, kind == 3 ? new int[] { 0, 1, 2, 3, 4, 5, 6, 7, 8 } : lib, used)) { continue; } return e; }
        throw new IllegalStateException("épisode non généré"); }

    // ---- références anti-raccourci (aucun accès aux règles) ----
    /** copie de la sortie de l'exemple d'étude dont l'entrée partage le plus de jetons avec la requête ; renvoie la prédiction. */
    static List<Integer> refCopyNearest(Episode e) { List<Integer> qt = new ArrayList<>(); e.query.tokens(qt, true); int best = -1; double bs = -1; for (int i = 0; i < e.support.size(); i++) { List<Integer> st = new ArrayList<>(); e.support.get(i).tokens(st, true); int common = 0; for (int x : qt) if (st.contains(x)) common++; double sc = common - 0.01 * Math.abs(st.size() - qt.size()); if (sc > bs) { bs = sc; best = i; } } return e.supportOut.get(best); }
    static List<Integer> refLast(Episode e) { return e.supportOut.get(e.supportOut.size() - 1); }
    static List<Integer> refFirst(Episode e) { return e.supportOut.get(0); }
    /** couleur la plus fréquente répétée autant que la longueur moyenne des sorties d'étude (fréquence + longueur). */
    static List<Integer> refFreq(Episode e) { Map<Integer, Integer> f = new HashMap<>(); int len = 0; for (List<Integer> o : e.supportOut) { len += o.size(); for (int c : o) f.merge(c, 1, Integer::sum); } int bc = -1, bv = -1; for (Map.Entry<Integer, Integer> en : f.entrySet()) if (en.getValue() > bv) { bv = en.getValue(); bc = en.getKey(); } List<Integer> o = new ArrayList<>(); for (int i = 0; i < Math.round((double) len / e.supportOut.size()); i++) o.add(bc); return o; }
    /** solveur symbolique exact (énumération) : suppose la bibliothèque connue ; non fourni aux modèles. */
    static List<Integer> solve(Episode e, int[] lib) { Set<Integer> uf = new TreeSet<>(); for (Node s : e.support) collect(s, uf); collect(e.query, uf); int[] used = uf.stream().mapToInt(Integer::intValue).toArray(); int nf = used.length, L = lib.length, total = 1; for (int i = 0; i < nf; i++) total *= L; int[] op = new int[NF];
        // couleurs : déduites des exemples primitifs
        int[] pc = new int[NP]; Arrays.fill(pc, -1); for (int i = 0; i < e.support.size(); i++) if (e.support.get(i).prim >= 0) pc[e.support.get(i).prim] = e.supportOut.get(i).get(0) - C0;
        for (int code = 0; code < total; code++) { int c = code; for (int i = 0; i < nf; i++) { op[used[i]] = lib[c % L]; c /= L; } boolean ok = true; for (int i = 0; i < e.support.size() && ok; i++) if (!e.supportOut.get(i).equals(eval(e.support.get(i), pc, op))) ok = false; if (ok) { List<Integer> a = eval(e.query, pc, op); if (a != null) return a; } } return null; }

    // ---- organisations développementales à contenu identique ----
    /** Unité du pool : e1 (base), e2 (même structure, surface variée : mots, couleurs, ordre), e3 (paire minimale : même requête et mêmes mots, une opération modifiée). */
    static final class Unit { Episode e1, e2, e3; int difficulty; }
    static Unit unit(Random r, int level) {
        for (int t = 0; t < 100; t++) { Episode e1 = gen(r, level, 0, level >= 2); Unit u = new Unit(); u.e1 = e1; u.difficulty = (level - 1) * 2 + (e1.depth - 1);
            // e2 : même structure d'opérations et même squelette de requête, surface variée : on rejoue avec un autre graine de surface via re-génération contrainte
            Episode e2 = null; for (int k = 0; k < 40 && e2 == null; k++) { Episode c = gen(r, level, 0, level >= 2); if (c.depth == e1.depth && opSignature(c).equals(opSignature(e1))) e2 = c; } if (e2 == null) continue; u.e2 = e2;
            // e3 : paire minimale : changer l'opération d'un mot-fonction utilisé par la requête, garder mots/couleurs/requête, régénérer l'étude cohérente
            Episode e3 = minimalPair(r, e1, level); if (e3 == null) continue; u.e3 = e3; return u; }
        throw new IllegalStateException("unité"); }
    static String opSignature(Episode e) { int[] a = new int[NF]; int k = 0; for (int i = 0; i < NF; i++) if (e.fwOp[i] != 0 || true) a[k++] = ARITY[e.fwOp[i]]; Set<Integer> uf = new TreeSet<>(); collect(e.query, uf); StringBuilder sb = new StringBuilder(); for (int f : uf) sb.append(OPN[e.fwOp[f]]).append(','); return sb.toString(); }
    static Episode minimalPair(Random r, Episode e1, int level) { int[] lib = level == 1 ? LVL1_OPS : TRAIN_OPS; Set<Integer> uf = new TreeSet<>(); collect(e1.query, uf); List<Integer> fl = new ArrayList<>(uf); Collections.shuffle(fl, r);
        for (int f : fl) { for (int o : lib) { if (o == e1.fwOp[f] || ARITY[o] != ARITY[e1.fwOp[f]]) continue; Episode e = new Episode(); e.primColor = e1.primColor.clone(); e.fwOp = e1.fwOp.clone(); e.fwOp[f] = o; e.query = e1.query; e.kind = e1.kind; e.depth = e1.depth;
                for (Node s : e1.support) { e.support.add(s); e.supportOut.add(eval(s, e.primColor, e.fwOp)); } e.answer = eval(e.query, e.primColor, e.fwOp); if (e.answer.equals(e1.answer) || e.answer.size() > 24) continue; Set<Integer> u2 = new TreeSet<>(); for (Node s : e.support) collect(s, u2); collect(e.query, u2); if (!identifiable(e, lib, u2.stream().mapToInt(Integer::intValue).toArray())) continue; return e; } } return null; }
    /** organisation : "D0" mélange ; "D1" difficulté croissante ; "D2" répétition avec variation (e1,e2 consécutifs) ; "D3" comparaison (e1,e3 consécutifs) ; "D4" épisodique : mélange d'épisodes dont toutes les requêtes sont des compositions inédites (= e1 seulement ré-échantillonnés ; contenu différent par construction, signalé). Les D0–D3 contiennent exactement les mêmes épisodes. */
    static List<Episode> organize(List<Unit> pool, String org, Random r) { List<Episode> out = new ArrayList<>(); List<Unit> us = new ArrayList<>(pool);
        switch (org) {
            case "D1": us.sort(Comparator.comparingInt(u -> u.difficulty)); for (Unit u : us) { out.add(u.e1); out.add(u.e2); out.add(u.e3); } return out;
            case "D2": { List<Episode> rest = new ArrayList<>(); Collections.shuffle(us, r); for (Unit u : us) { out.add(u.e1); out.add(u.e2); rest.add(u.e3); } Collections.shuffle(rest, r); out.addAll(rest); return out; }
            case "D3": { List<Episode> rest = new ArrayList<>(); Collections.shuffle(us, r); for (Unit u : us) { out.add(u.e1); out.add(u.e3); rest.add(u.e2); } Collections.shuffle(rest, r); out.addAll(rest); return out; }
            default: for (Unit u : us) { out.add(u.e1); out.add(u.e2); out.add(u.e3); } Collections.shuffle(out, r); return out; } }
}
