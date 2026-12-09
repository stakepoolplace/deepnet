package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — HCMT-01 : adaptateur {@link HcmtWorld} → {@link Hcmt} et point d'entrée des conditions H0–H6 (PROTOCOL_V21_HCMT01.md ; pilote NON lancé par ce code).
 * Graine de monde (world) ≠ graine d'initialisation (seed). Information privilégiée : frontières (PROVIDED seulement), état intermédiaire (cons0/consL, déclarés).
 * usage : HcmtRun <H0..H6[+local][+lv2][+cons][+var][+notok]> <PROVIDED|SURPRISAL|POLICY> <monde> <graine> <maj> [evalEvery]
 */
public final class HcmtRun {
    /** conversion d'un épisode : contenu = [1, queryPos) ; frontières de contenu = unitEnds ; réponse en 12 classes ; contexte. */
    static Hcmt.In toIn(HcmtWorld.Episode e) { Hcmt.In x = new Hcmt.In(); x.tok = e.tokens.clone(); x.from = 1; x.kind = Arrays.asList(HcmtWorld.KINDS).indexOf(e.kind); int m = x.tok.length - 2; x.ends = new boolean[m]; for (int i = 0; i < m; i++) x.ends[i] = e.unitEnds[1 + i] == 1;
        x.state = e.state.clone(); x.answer = e.answer; x.ctx = e.context; x.offset = 0;
        if (e.phraseEnds != null) { List<Boolean> l = new ArrayList<>(); for (int i = 0; i < m; i++) if (x.ends[i] || i == m - 1) l.add(e.phraseEnds[1 + i] == 1); x.ends2 = new boolean[l.size()]; for (int j = 0; j < l.size(); j++) x.ends2[j] = l.get(j); } return x; }
    /** exécuteur fonctionnel du monde (pour la récompense de N3) : lecture des lettres par le lexique, application des fonctions affines ; autres jetons ignorés. */
    static Hcmt.Executor executor(HcmtWorld w) { int maxN = 1; for (int[] wd : w.words) maxN += wd.length; int[][] trie = new int[maxN][HcmtWorld.NL]; for (int[] t : trie) Arrays.fill(t, -1); int[] leaf = new int[maxN]; Arrays.fill(leaf, -1); int nn = 1;
        for (int k = 0; k < w.words.length; k++) { int c = 0; for (int ch : w.words[k]) { if (trie[c][ch] < 0) trie[c][ch] = nn++; c = trie[c][ch]; } leaf[c] = k; }
        return (s, tok, a, b) -> { int c = 0; for (int i = a; i < b; i++) { int ch = tok[i]; if (ch >= HcmtWorld.NL) { c = 0; continue; } int nx = trie[c][ch]; if (nx < 0) { c = 0; nx = trie[0][ch]; if (nx < 0) continue; } c = nx; if (leaf[c] >= 0) { s = w.apply(w.wordF[leaf[c]], s); c = 0; } } return s; }; }

    /** cond = H0..H6 suivi d'options « +local » (unités locales), « +lv2 » (deuxième niveau conceptuel actif, segmentation FIXED de largeur 2), « +cons » (conséquences intermédiaires, PRIVILÉGIÉ), « +var » (anti-effondrement), « +notok » (sans perte de jeton), « +noans » (sans réponse), « +lv2p » (niveau 2 aux frontières de phrases fournies, PRIVILÉGIÉ), « +idiom » (monde avec idiomes, taux 0,3), « +nocpt » (sans prédiction conceptuelle). T0 : témoin plat + frontières + TREE (paramètres appariés à H3+local) ; T0P : T0 + prédiction de l'unité suivante.
     *  H0 plat ; H0B plat + frontières d'unités fournies (information appariée) ; H0BP H0B + prédiction de l'unité suivante (objectif apparié à H2) ; H1 hiérarchie sans prédiction conceptuelle ; H2 + prédiction conceptuelle (InfoNCE, cible EMA) ; H3 + TREE pour la réponse ; H4 + descendant ; H5 + récupération associative REL ; H6 + projections contextuelles. */
    static Hcmt.Cfg cfg(String spec, String units) { String[] f = spec.split("\\+"); String cond = f[0]; Set<String> o = new HashSet<>(Arrays.asList(f).subList(1, f.length));
        Hcmt.Cfg c = new Hcmt.Cfg(); c.V = HcmtWorld.VOCAB; c.nAns = HcmtWorld.NF; c.nState = HcmtWorld.NS; c.nCtx = HcmtWorld.NCTX; c.seg1 = Hcmt.Seg.valueOf(units); c.pos0 = Hcmt.Pos.REL; c.posL = Hcmt.Pos.REL;
        if (o.contains("cons")) c.wCons0 = 0.5; if (o.contains("notok")) c.wTok = 0; if (o.contains("noans")) c.wAns = 0;
        if (cond.startsWith("T5")) { c.flat = true; c.flatBnd = true; c.treeAns = true; if (!o.contains("nocpt")) { c.wConcept = 1; c.emaTarget = true; } for (String x : o) if (x.startsWith("loop")) c.flatLoops = Integer.parseInt(x.substring(4)); return c; } // témoin plat apparié à H5+local (paramètres actifs ; calcul via +loopK) : frontières, TREE de réponse, prédiction conceptuelle sauf +nocpt
        if (cond.startsWith("T0")) { c.flat = true; c.flatBnd = true; c.treeAns = true; if (cond.equals("T0P")) { c.wConcept = 1; c.emaTarget = true; } if (cond.equals("T0M")) c.flatPool = true; return c; } // témoin plat + frontières + TREE sur les états de fin d'unité (sans niveau conceptuel)
        int h = Integer.parseInt(cond.substring(1, 2)); if (h == 0) { c.flat = true; if (cond.startsWith("H0B")) c.flatBnd = true; if (cond.startsWith("H0BP")) { c.wConcept = 1; c.emaTarget = true; } return c; }
        if (o.contains("route1")) c.route = 1; if (o.contains("route1g")) c.route = 2; // ROUTE-01 : routage oracle (1) ou contrôle « gradient seul » (2)
        if (h >= 2) { c.wConcept = 1; c.emaTarget = true; } if (h >= 3) c.treeAns = true; if (h >= 4) c.td = true; if (h >= 5) c.assoc = true; if (h >= 6) c.ctxProj = true;
        if (o.contains("cons")) c.wConsL = 0.5; if (o.contains("var")) c.wVar = 0.1; if (o.contains("local")) c.localUnits = true; if (o.contains("lv2")) { c.levels = 2; c.segUp = Hcmt.Seg.FIXED; c.fixedW = 2; } if (o.contains("lv2p")) { c.levels = 2; c.segUp = Hcmt.Seg.PROVIDED; } if (o.contains("nocpt")) { c.wConcept = 0; c.emaTarget = false; } if (o.contains("tC")) c.treeIn = "C"; if (o.contains("tEC")) c.treeIn = "EC"; if (o.contains("tSK")) { c.treeIn = "SK"; c.wStab = 1; } if (o.contains("selfc")) c.selfConcept = true; if (o.contains("fold")) c.fold = 0.5; if (o.contains("tSE")) c.treeIn = "SE"; if (o.contains("stab")) c.wStab = 1; return c; }
    /** H0 : largeur du MLP choisie pour apparier le nombre de paramètres de la condition hiérarchique de référence (H2 mêmes options). */
    static Hcmt make(String spec, String units, long seed) { Hcmt.Cfg c = cfg(spec, units);
        if (!c.flat && !c.treeIn.equals("E")) { Hcmt.Cfg c0 = c.copy(); c0.treeIn = "E"; c0.wStab = 0; int target = new Hcmt(c0, seed).params(); Hcmt best = null; for (int dff = 32; dff <= 128; dff += 4) { Hcmt.Cfg cf = c.copy(); cf.dff = dff; Hcmt mm = new Hcmt(cf, seed); if (best == null || Math.abs(mm.params() - target) < Math.abs(best.params() - target)) best = mm; } return best; } // L1–L3 : capacité appariée à L0 (dff réduit)
        if (!c.flat) return new Hcmt(c, seed);
        if (spec.startsWith("T5")) { // appariement sur les paramètres ACTIFS de H5+local (mêmes options nocpt), recherche de dff ; boucles sans paramètres supplémentaires
            Hcmt.Cfg rc = cfg("H5+local" + (spec.contains("+nocpt") ? "+nocpt" : ""), units); long target = activeParams(new Hcmt(rc, seed)); Hcmt best = null; long bestA = 0;
            for (int dff = 64; dff <= 1024; dff += 16) { Hcmt.Cfg cf = c.copy(); cf.dff = dff; Hcmt m = new Hcmt(cf, seed); long ap = activeParams(m); if (best == null || Math.abs(ap - target) < Math.abs(bestA - target)) { best = m; bestA = ap; } if (ap > target * 1.1) break; }
            return best; }
        String ref = (spec.startsWith("T0") ? "H3+local" : "H2") + spec.substring(spec.startsWith("H0BP") ? 4 : spec.startsWith("T0P") || spec.startsWith("T0M") ? 3 : spec.startsWith("H0B") || spec.startsWith("T0") ? (spec.startsWith("T0") ? 2 : 3) : 2); int target = new Hcmt(cfg(ref, units), seed).params(); Hcmt best = null; for (int dff = 64; dff <= 1024; dff += 16) { Hcmt.Cfg cf = c.copy(); cf.dff = dff; Hcmt m = new Hcmt(cf, seed); if (best == null || Math.abs(m.params() - target) < Math.abs(best.params() - target)) best = m; } return best; }

    static double acc(Hcmt m, HcmtWorld w, HcmtWorld.Split s, String kind, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { HcmtWorld.Episode e = kind == null ? w.gen(r, s) : w.gen(r, s, kind); if (m.predictAns(toIn(e), null) == e.answer) ok++; } return ok / (double) N; }
    static double neutralDrop(Hcmt m, HcmtWorld w, int N, long seed) { if (m.cfg.flat) return Double.NaN; Random r = new Random(seed); int a = 0, b = 0; Hcmt.Interv iv = new Hcmt.Interv(); iv.neutral = new boolean[m.cfg.levels]; Arrays.fill(iv.neutral, true);
        for (int i = 0; i < N; i++) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL); Hcmt.In x = toIn(e); if (m.predictAns(x, null) == e.answer) a++; if (m.predictAns(x, iv) == e.answer) b++; } return (a - b) / (double) N; }

    // ------------------------------------------------------------------ diagnostics d'apprenabilité (P0–P6)
    static String key(int[] tok, int a, int b) { StringBuilder k = new StringBuilder(); for (int i = a; i < b; i++) k.append(tok[i]).append('.'); return k.toString(); }
    /** clés des unités (suites de jetons) selon les frontières utilisées par le modèle. */
    static List<String> unitKeys(Hcmt.In x, boolean[] ends) { List<String> ks = new ArrayList<>(); int st = 0; for (int i = 0; i < ends.length; i++) if (ends[i] || i == ends.length - 1) { ks.add(key(x.tok, x.from + st, x.from + i + 1)); st = i + 1; } return ks; }
    static final class Bigram { final Map<String, Map<String, Integer>> c = new HashMap<>();
        Bigram(HcmtWorld w, int N, long seed) { Random r = new Random(seed); for (int i = 0; i < N; i++) { Hcmt.In x = toIn(w.gen(r, HcmtWorld.Split.TRAIN)); List<String> k = unitKeys(x, x.ends); for (int j = 0; j + 1 < k.size(); j++) c.computeIfAbsent(k.get(j), z -> new HashMap<>()).merge(k.get(j + 1), 1, Integer::sum); } }
        String pred(String prev, List<String> cands) { Map<String, Integer> m = c.getOrDefault(prev, Map.of()); String b = cands.get(0); int bc = -1; for (String k : cands) { int v = m.getOrDefault(k, 0); if (v > bc) { bc = v; b = k; } } return b; } }
    /** P0 intra-mot ; P2 prédiction conceptuelle (top-1 parmi les unités de l'épisode, comparée par identité de forme) et référence bigramme ; effondrement (écart-type, cosinus) de E et de la cible. */
    static double[] diag(Hcmt m, HcmtWorld w, Bigram bg, int N, long seed) { Random r = new Random(seed); int iw = 0, iwOk = 0, cp = 0, cpOk = 0, bgOk = 0; List<double[]> es = new ArrayList<>(), ts = new ArrayList<>();
        for (int i = 0; i < N; i++) { HcmtWorld.Episode ep = w.gen(r, HcmtWorld.Split.VAL); Hcmt.In x = toIn(ep); Tape.reset(); Hcmt.R R = m.fwd(x, null, null);
            for (int t = 0; t + 1 < ep.length(); t++) if (ep.wordIds[t] >= 0 && ep.unitEnds[t] == 0) { iw++; int b = 0; for (int v = 1; v < m.cfg.V; v++) if (R.l0.get(t, v) > R.l0.get(t, b)) b = v; if (b == ep.tokens[t + 1]) iwOk++; }
            Mat q, tg; int J; List<String> ks = unitKeys(x, R.ends1);
            if (m.cfg.flat) { if (R.fq == null) continue; tg = m.flatTargets(x); J = tg.r; q = Hcmt.lnc(R.fq); for (int j = 0; j < J; j++) ts.add(tg.copyOfRow(j)); }
            else { Hcmt.Level.Out o = R.outs.get(0); J = o.J; if (J < 2) continue; tg = m.target(x, R, 0); for (int j = 0; j < J; j++) { es.add(o.E.copyOfRow(j)); ts.add(tg.copyOfRow(j)); } q = Hcmt.lnc(o.Pred); }
            Mat tn = Hcmt.lnc(tg);
            for (int j = 0; j + 1 < J; j++) { int b = 0; double bs = -1e18; for (int k = 0; k < J; k++) { double sc = 0; for (int d = 0; d < Hcmt.D; d++) sc += q.get(j, d) * tn.get(k, d); if (sc > bs) { bs = sc; b = k; } } cp++; if (ks.get(b).equals(ks.get(j + 1))) cpOk++; if (bg.pred(ks.get(j), ks).equals(ks.get(j + 1))) bgOk++; } }
        double[] ce = es.isEmpty() ? new double[] { Double.NaN, Double.NaN } : Hcmt.collapseStats(es.subList(0, Math.min(400, es.size()))), ct = ts.isEmpty() ? new double[] { Double.NaN, Double.NaN } : Hcmt.collapseStats(ts.subList(0, Math.min(400, ts.size())));
        return new double[] { iwOk / (double) Math.max(1, iw), cp == 0 ? Double.NaN : cpOk / (double) cp, cp == 0 ? Double.NaN : bgOk / (double) cp, ce[0], ce[1], ct[0], ct[1] }; }
    /** P1 : décodabilité linéaire (régression softmax ajustée sur TRAIN) (0) de l'identité de forme de l'unité, testée sur VAL (triviale avec unités locales : contrôle) ;
     *  (1) de l'identité FONCTIONNELLE sur un synonyme RETENU : la sonde fid est ajustée sans le second synonyme des fid à deux réalisations et testée sur lui (hasard 1/12). */
    static double[] probes(Hcmt m, HcmtWorld w, int Ntr, int Nte) { if (m.cfg.flat) return new double[] { Double.NaN, Double.NaN };
        Map<String, Integer> formIx = new HashMap<>(); List<double[]> X = new ArrayList<>(); List<int[]> Y = new ArrayList<>(); List<double[]> Xt = new ArrayList<>(); List<int[]> Yt = new ArrayList<>();
        for (int pass = 0; pass < 2; pass++) { Random r = new Random(pass == 0 ? 71 : 72); int N = pass == 0 ? Ntr : Nte;
            for (int i = 0; i < N; i++) { HcmtWorld.Episode ep = w.gen(r, pass == 0 ? HcmtWorld.Split.TRAIN : HcmtWorld.Split.VAL); Hcmt.In x = toIn(ep); Tape.reset(); Hcmt.R R = m.fwd(x, null, null); Hcmt.Level.Out o = R.outs.get(0); int st = 0, j = 0;
                for (int t = 0; t < o.ends.length; t++) if (o.ends[t]) { int a = x.from + st, b = x.from + t + 1; String k = key(x.tok, a, b); Integer fi = formIx.get(k); if (fi == null) { if (pass == 1) { st = t + 1; j++; continue; } fi = formIx.size(); formIx.put(k, fi); }
                    int wid = ep.wordIds[a] >= 0 && ep.wordIds[b - 1] == ep.wordIds[a] && ep.unitEnds[b - 1] == 1 ? ep.wordIds[a] : -1; int fid = wid >= 0 ? w.wordF[wid] : -1; boolean heldSyn = wid >= 0 && w.fWords[fid].length > 1 && w.fWords[fid][1] == wid;
                    (pass == 0 ? X : Xt).add(o.E.copyOfRow(j)); (pass == 0 ? Y : Yt).add(new int[] { fi, heldSyn ? -1 : fid, heldSyn ? fid : -1 }); st = t + 1; j++; } } }
        double[] out = new double[2]; for (int lab = 0; lab < 2; lab++) { int K = lab == 0 ? formIx.size() : HcmtWorld.NF; List<double[]> xs = new ArrayList<>(); List<Integer> ys = new ArrayList<>(); for (int i = 0; i < X.size(); i++) if (Y.get(i)[lab] >= 0) { xs.add(X.get(i)); ys.add(Y.get(i)[lab]); }
            double[][] Wt = softmaxFit(xs, ys, K); int ok = 0, n = 0; int tl = lab == 0 ? 0 : 2; List<double[]> te = new ArrayList<>(Xt); List<int[]> ty = new ArrayList<>(Yt); if (lab == 1) { te.addAll(X); ty.addAll(Y); }
            for (int i = 0; i < te.size(); i++) { int y = ty.get(i)[tl]; if (y < 0) continue; n++; if (argmaxLin(Wt, te.get(i)) == y) ok++; } out[lab] = n == 0 ? Double.NaN : ok / (double) n; } return out; }
    static double[][] softmaxFit(List<double[]> xs, List<Integer> ys, int K) { int D = Hcmt.D; double[][] W = new double[K][D + 1]; int n = xs.size(); for (int it = 0; it < 300; it++) { double[][] G = new double[K][D + 1];
            for (int i = 0; i < n; i++) { double[] x = xs.get(i); double[] z = new double[K]; double mx = -1e18; for (int k = 0; k < K; k++) { double s = W[k][D]; for (int d = 0; d < D; d++) s += W[k][d] * x[d]; z[k] = s; mx = Math.max(mx, s); } double sum = 0; for (int k = 0; k < K; k++) { z[k] = Math.exp(z[k] - mx); sum += z[k]; }
                for (int k = 0; k < K; k++) { double gk = z[k] / sum - (k == ys.get(i) ? 1 : 0); for (int d = 0; d < D; d++) G[k][d] += gk * x[d]; G[k][D] += gk; } }
            for (int k = 0; k < K; k++) for (int d = 0; d <= D; d++) W[k][d] -= 0.5 * (G[k][d] / n + (d < D ? 1e-3 * W[k][d] : 0)); } return W; }
    static int argmaxLin(double[][] W, double[] x) { int b = 0; double bs = -1e18; for (int k = 0; k < W.length; k++) { double s = W[k][W[k].length - 1]; for (int d = 0; d < x.length; d++) s += W[k][d] * x[d]; if (s > bs) { bs = s; b = k; } } return b; }
    /** chute d'exactitude VAL sous une intervention. */
    static double drop(Hcmt m, HcmtWorld w, Hcmt.Interv iv, String kind, int N, long seed) { Random r = new Random(seed); int a = 0, b = 0; for (int i = 0; i < N; i++) { HcmtWorld.Episode e = kind == null ? w.gen(r, HcmtWorld.Split.VAL) : w.gen(r, HcmtWorld.Split.VAL, kind); Hcmt.In x = toIn(e); if (m.predictAns(x, null) == e.answer) a++; if (m.predictAns(x, iv) == e.answer) b++; } return (a - b) / (double) N; }
    /** remplace la 1re occurrence du mot wid par le mot w2 dans l'épisode (frontières recalculées ; états non observés). */
    static Hcmt.In swapWord(HcmtWorld w, HcmtWorld.Episode e, int pos, int w2) { int[] s1 = w.words[e.wordIds[pos]], s2 = w.words[w2]; int n = e.length(), n2 = n - s1.length + s2.length; int[] tok = new int[n2]; boolean[] endAll = new boolean[n2];
        int k = 0; for (int t = 0; t < pos; t++) { tok[k] = e.tokens[t]; endAll[k++] = e.unitEnds[t] == 1; } for (int i = 0; i < s2.length; i++) { tok[k] = s2[i]; endAll[k++] = i == s2.length - 1; } for (int t = pos + s1.length; t < n; t++) { tok[k] = e.tokens[t]; endAll[k++] = e.unitEnds[t] == 1; }
        Hcmt.In x = new Hcmt.In(); x.tok = tok; x.from = 1; x.ends = new boolean[n2 - 2]; for (int i = 0; i < n2 - 2; i++) x.ends[i] = endAll[1 + i]; x.state = new int[n2]; Arrays.fill(x.state, -1); x.answer = -1; x.ctx = e.context; return x; }
    /** §7 substituabilité (COMP, VAL) : part des réponses du modèle inchangées quand un mot est remplacé par son SYNONYME (attendu 1) ou par un mot d'une autre fonction (attendu bas) ;
     *  similarité cosinus de E entre synonymes et entre non-synonymes (même position). */
    static double[] substitution(Hcmt m, HcmtWorld w, int N, long seed) { Random r = new Random(seed); int ns = 0, us = 0, no = 0, uo = 0; double cs = 0, co = 0; int ncs = 0;
        while (ns < N) { HcmtWorld.Episode e = w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP); int pos = -1, syn = -1; for (int t = 1; t < e.length() && pos < 0; t++) if (e.wordIds[t] >= 0 && (t == 0 || e.wordIds[t - 1] != e.wordIds[t] || e.unitEnds[t - 1] == 1)) { int f = w.wordF[e.wordIds[t]]; if (w.fWords[f].length > 1) { pos = t; syn = w.fWords[f][0] == e.wordIds[t] ? w.fWords[f][1] : w.fWords[f][0]; } }
            if (pos < 0) continue; int other; do other = r.nextInt(HcmtWorld.NW); while (w.wordF[other] == w.wordF[e.wordIds[pos]]);
            Hcmt.In x = toIn(e), xs = swapWord(w, e, pos, syn), xo = swapWord(w, e, pos, other); int a0 = m.predictAns(x, null); ns++; no++; if (m.predictAns(xs, null) == a0) us++; if (m.predictAns(xo, null) == a0) uo++;
            if (!m.cfg.flat) { int j = 0; for (int i = 0; i < pos - 1; i++) if (x.ends[i]) j++; Tape.reset(); Mat E0 = m.fwd(x, null, null).outs.get(0).E; Tape.reset(); Mat Es = m.fwd(xs, null, null).outs.get(0).E; Tape.reset(); Mat Eo = m.fwd(xo, null, null).outs.get(0).E; if (j < E0.r && j < Es.r && j < Eo.r && E0.r == Es.r && E0.r == Eo.r) { cs += cos(E0.copyOfRow(j), Es.copyOfRow(j)); co += cos(E0.copyOfRow(j), Eo.copyOfRow(j)); ncs++; } } } // unités découvertes : l'indice vrai j peut ne pas exister (défaut corrigé après le pilote 1)
        return new double[] { us / (double) ns, uo / (double) no, ncs == 0 ? Double.NaN : cs / ncs, ncs == 0 ? Double.NaN : co / ncs }; }
    static double cos(double[] a, double[] b) { double ab = 0, aa = 0, bb = 0; for (int i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; } return ab / Math.sqrt(aa * bb + 1e-12); }
    /** CTX : cohérence contrefactuelle (paires même épisode, contexte changé ; les deux réponses justes). */
    static double ctxCoherence(Hcmt m, HcmtWorld w, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { HcmtWorld.Episode[] p = w.contextPair(r, HcmtWorld.Split.VAL); if (m.predictAns(toIn(p[0]), null) == p[0].answer && m.predictAns(toIn(p[1]), null) == p[1].answer) ok++; } return ok / (double) N; }

    /** FLATCTL (directive « fermeture fonctionnelle » §2) : capacité réellement active et calcul, mesurés sur un modèle JUMEAU (même spécification, même graine) et 16 épisodes TRAIN d'une graine propre ;
     *  alloués = tous les tenseurs ; actifs = éléments de tenseurs ayant reçu un gradient non nul sur ces 16 épisodes (empirique, local aux données) ; nœuds = taille moyenne du ruban par épisode ; ms = passe avant + arrière moyenne (après 20 épisodes d'échauffement). */
    /** paramètres ACTIFS (gradient non nul sur 16 épisodes TRAIN de tous types, monde 0 de développement) ; ne modifie pas le modèle (copie des gradients restaurée à zéro). */
    static long activeParams(Hcmt t) { HcmtWorld w = new HcmtWorld(0); boolean hadEma = t.ema != null; if (t.cfg.emaTarget && !hadEma) t.initEma(); Object[] aux = t.auxState(); Random r = new Random(4242); t.ps.zeroGrad(); for (int i = 0; i < 16; i++) { Hcmt.In e = toIn(w.gen(r, HcmtWorld.Split.TRAIN)); Tape.reset(); Mat l = t.loss(e, new Random(1), null); if (l != null) Tape.backward(l); }
        long act = 0; for (Param p : t.ps.all()) { for (double g : p.g) if (g != 0) { act += p.g.length; break; } } t.ps.zeroGrad(); Tape.reset(); t.restoreAux(aux); if (!hadEma) t.ema = null; return act; }
    static String activeCost(String cond, String units, long seed, HcmtWorld w) { Hcmt t = make(cond, units, seed); if (t.cfg.emaTarget) t.initEma(); Random r = new Random(4242); List<Hcmt.In> eps = new ArrayList<>(); for (int i = 0; i < 16; i++) eps.add(toIn(w.gen(r, HcmtWorld.Split.TRAIN)));
        t.ps.zeroGrad(); long nodes = 0; for (Hcmt.In e : eps) { Tape.reset(); Mat l = t.loss(e, new Random(1), null); nodes += Tape.size(); if (l != null) Tape.backward(l); }
        long alloc = 0, act = 0, actT = 0, nT = 0; StringBuilder inact = new StringBuilder(); for (Param p : t.ps.all()) { alloc += p.g.length; nT++; boolean any = false; for (double g : p.g) if (g != 0) { any = true; break; } if (any) { act += p.g.length; actT++; } else inact.append(p.name).append(','); }
        t.ps.zeroGrad(); for (int k = 0; k < 20; k++) { Hcmt.In e = eps.get(k % 16); Tape.reset(); Mat l = t.loss(e, new Random(1), null); if (l != null) Tape.backward(l); } t.ps.zeroGrad();
        long t0 = System.nanoTime(); for (int k = 0; k < 48; k++) { Hcmt.In e = eps.get(k % 16); Tape.reset(); Mat l = t.loss(e, new Random(1), null); if (l != null) Tape.backward(l); } double ms = (System.nanoTime() - t0) / 48e6; t.ps.zeroGrad(); Tape.reset();
        return "COUT parametres_alloues=" + alloc + " parametres_actifs=" + act + " tenseurs_actifs=" + actT + "/" + nT + " noeuds_par_episode=" + (nodes / 16) + " ms_avant_arriere=" + Hcmt.f3(ms) + " inactifs=" + inact; }
    /** J2 : phases explicites (voir main). */
    static final class Phases implements java.io.Serializable { private static final long serialVersionUID = 1L; final int[] end; final String[][] types; final Map<String, List<Hcmt.In>> buf = new HashMap<>(); final Map<String, Integer> seen = new HashMap<>(), fresh = new TreeMap<>(), replay = new TreeMap<>(); final Random rr = new Random(424242); static final int CAP = 1000;
        Phases(String spec, int upd) { String[] p = spec.split("/"); end = new int[p.length]; types = new String[p.length][]; int acc = 0;
            for (int i = 0; i < p.length; i++) { String[] q = p[i].split("="); acc += Integer.parseInt(q[0]); end[i] = acc; types[i] = q[1].split("\\+"); for (String t : types[i]) { String k = t.startsWith("r") ? t.substring(1) : t; if (!Arrays.asList(HcmtWorld.KINDS).contains(k)) throw new IllegalArgumentException("type inconnu " + t); } }
            if (acc != upd) throw new IllegalArgumentException("somme des phases " + acc + " != maj " + upd); }
        int phase(int s) { int i = 0; while (s >= end[i]) i++; return i; }
        Hcmt.In draw(int s, HcmtWorld w, Random r) { String[] ts = types[phase(s)]; String t = ts[r.nextInt(ts.length)];
            if (t.startsWith("r")) { String k = t.substring(1); List<Hcmt.In> b = buf.get(k); if (b == null || b.isEmpty()) throw new IllegalStateException("rejeu de " + k + " sans épisode stocké"); replay.merge(k, 1, Integer::sum); return b.get(r.nextInt(b.size())); }
            Hcmt.In x = toIn(w.gen(r, HcmtWorld.Split.TRAIN, t)); fresh.merge(t, 1, Integer::sum); int n = seen.merge(t, 1, Integer::sum); List<Hcmt.In> b = buf.computeIfAbsent(t, k -> new ArrayList<>());
            if (b.size() < CAP) b.add(x); else { int j = rr.nextInt(n); if (j < CAP) b.set(j, x); } return x; }
        String report() { return "EXPOSITION frais=" + fresh + " rejeu=" + replay + " (episodes ; maj-equivalents = /16)"; } }

    /** usage : HcmtRun spec unites monde graine maj [evalEvery] [régime : ALL | types | CUM:types | SEQ:types | SEQR:types] */
    public static void main(String[] a) throws java.io.IOException { String cond = a[0], units = a[1]; long world = Long.parseLong(a[2]), seed = Long.parseLong(a[3]); int upd = Integer.parseInt(a[4]); int every = a.length > 5 ? Integer.parseInt(a[5]) : 500; String kinds = a.length > 6 ? a[6] : "ALL"; long t0 = System.currentTimeMillis();
        // régime : ALL | types (mélange) | CUM:types (étapes égales, types cumulés) | SEQ:types (un type par étape) | SEQR:types (un type par étape + rejeu de 20 % d'épisodes STOCKÉS des étapes antérieures, tampon 1 000)
        String mode = kinds.contains(":") ? kinds.substring(0, kinds.indexOf(':')) : "MIX"; String[] ks = kinds.equals("ALL") || mode.equals("PH") ? null : (kinds.contains(":") ? kinds.substring(kinds.indexOf(':') + 1) : kinds).split(",");
        // J2 (directive 2026-12-08, §7) : régime à phases explicites « PH:L1=T+T/L2=T+rT/… » ; chaque phase tire uniformément parmi ses types ; « rX » = épisode STOCKÉ de X
        // (réservoir de 1 000 épisodes frais de X par type, échantillonnage par réservoir avec un générateur séparé) ; la somme des L doit valoir maj. Comptage exposition / uniques / répétitions.
        Phases ph = mode.equals("PH") ? new Phases(kinds.substring(3), upd) : null;
        List<List<Hcmt.In>> buffer = new ArrayList<>(); final int BUF = 1000; if (ks != null) for (int i = 0; i < ks.length; i++) buffer.add(new ArrayList<>());
        HcmtWorld w = new HcmtWorld(world); if (cond.contains("+idiom")) w.idiomRate = 0.3; Hcmt m = make(cond, units, seed); if (m.cfg.emaTarget) m.initEma(); Hcmt.Executor ex = executor(w); Bigram bg = new Bigram(w, 3000, 5);
        System.out.println("HCMTRUN cond=" + cond + " unites=" + units + " monde=" + world + " graine=" + seed + " maj=" + upd + " types=" + kinds + " params=" + m.params() + " pos=REL local=" + m.cfg.localUnits + " niveaux=" + (m.cfg.flat ? 0 : m.cfg.levels));
        if (Boolean.getBoolean("hcmt.cost")) System.out.println(activeCost(cond, units, seed, w)); // FLATCTL : paramètres alloués / actifs, nœuds du ruban, temps (sur un JUMEAU : le modèle entraîné n'est pas touché)
        // options par propriétés système (directive du 2026-12-07 soir) : chargement/gel de modules (J1, J4, J5), sauvegarde, audit des gradients, diagnostics finaux
        String load = System.getProperty("hcmt.load", ""); for (String spec : load.split(";")) if (!spec.isBlank()) { String[] pp = spec.split(":"); String[] pref = pp.length > 1 ? pp[1].split(",") : new String[0]; System.out.println("CHARGEMENT " + pp[0] + " prefixes=" + Arrays.toString(pref) + " valeurs=" + m.loadParams(pp[0], pref)); }
        String[] frz = System.getProperty("hcmt.freeze", "").isBlank() ? new String[0] : System.getProperty("hcmt.freeze").split(","); String[] unf = System.getProperty("hcmt.unfreeze", "").isBlank() ? new String[0] : System.getProperty("hcmt.unfreeze").split(",");
        if (frz.length > 0) { m.freeze(frz); System.out.println("GEL " + Arrays.toString(frz) + " degel_maj=" + Arrays.toString(unf) + " parametres_geles=" + m.frozen.stream().mapToInt(p -> p.v.length).sum()); }
        m.localAdamClock = Boolean.getBoolean("hcmt.localAdamClock"); m.suspendAdam = Boolean.getBoolean("hcmt.suspendAdam"); // §8 : contrat SUSPEND (moments et âge repris au dégel) // J5 : horloge d'Adam locale au dégel (désactivée par défaut)
        // J4 (§4) : instantané INDÉPENDANT du mécanisme de gel (valeurs + moments d'Adam), comparé à chaque évaluation ; un gradient nul n'est pas un gel suffisant
        List<fr.rcrn.neural.ad.Param> gelP = new ArrayList<>(m.frozen); List<double[][]> gelS = new ArrayList<>(); for (fr.rcrn.neural.ad.Param p : gelP) gelS.add(fr.rcrn.neural.ad.AdamState.save(p));
        if (!load.isBlank()) { StringBuilder pc = new StringBuilder("AVANT_ENTRAINEMENT maj=0"); for (String k : HcmtWorld.KINDS) for (HcmtWorld.Split sp : new HcmtWorld.Split[] { HcmtWorld.Split.VAL, HcmtWorld.Split.TEST_STRUCT }) pc.append(" ").append(sp).append("/").append(k).append("=").append(Hcmt.f3(acc(m, w, sp, k, 200, 31 + sp.ordinal() * 7 + k.length()))); System.out.println(pc);
            if (Boolean.getBoolean("hcmt.repdiag")) System.out.println("AVANT_ENTRAINEMENT " + HcmtDiag2.repDiag(m, w, 300, 501)); }
        int saEvery = Integer.parseInt(System.getProperty("hcmt.stepaudit", "0"));
        int gaEvery = Integer.parseInt(System.getProperty("hcmt.gradaudit", "0")); String[] gaGroups = (m.cfg.flat ? ",s0.,treeF,predF,ans.,tok." : ",s0.,lv1.proj,lv1.st,lv1.tree,lv1.assoc,lv1.cp,lv1.pred,ans.,tok.").split(",", -1);
        if (gaEvery > 0) System.out.println("maj=0 " + HcmtDiag2.gradAudit(m, w, new Random(777), 16, gaGroups));
        Random r = new Random(seed * 1000 + world); long examples = 0; double[] comp = new double[Hcmt.COMP.length]; int nb = 0; int s0 = 0;
        // §9 (2026-12-08, deuxième audit Codex) : sauvegarde COMPLÈTE optionnelle (HcmtCheckpoint, fichier .full distinct du .bin) et reprise exacte de la trajectoire
        String fullAt = System.getProperty("hcmt.fullSaveAt", ""), resume = System.getProperty("hcmt.resume", ""); int stopAt = Integer.parseInt(System.getProperty("hcmt.stopAt", "0"));
        if (!resume.isBlank()) try { HcmtCheckpoint ck = HcmtCheckpoint.load(resume); ck.checkArgs(a); ck.restoreModel(m); r = ck.loopRandom(); examples = ck.examples; nb = ck.nb; System.arraycopy(ck.comp, 0, comp, 0, comp.length); s0 = ck.nextStep;
                if (ph != null) ph = (Phases) ck.phases(); buffer = ck.seqrBuffer(); gelP = ck.gelParams(m); gelS = ck.gelState();
                if (!ck.classesSha256.equals(HcmtCheckpoint.classesDigest(System.getProperty("java.class.path")))) System.out.println("AVERTISSEMENT classes différentes de la sauvegarde");
                System.out.println("REPRISE " + resume + " maj=" + s0 + " gel=" + m.frozen.size() + " horloge_globale=" + HcmtCheckpoint.clock(m.ps) + " ages_locaux=" + m.localAge.size()); }
            catch (ClassNotFoundException ex4) { throw new java.io.IOException(ex4); }
        if (s0 == 0) for (String fa : fullAt.split(",")) if (fa.trim().equals("0")) { String f = System.getProperty("hcmt.save", "hcmt") + ".maj0.full"; HcmtCheckpoint.capture(m, a, 0, examples, nb, comp, r, ph, buffer, gelP, gelS).save(f); System.out.println("SAUVEGARDE_COMPLETE maj=0 " + f); } // avant apprentissage (GRADDIAG-2)
        for (int s = s0; s < upd; s++) { List<Hcmt.In> b = new ArrayList<>(); int stage = ks == null ? 0 : Math.min(ks.length - 1, s * ks.length / upd);
            for (int i = 0; i < 16; i++) { Hcmt.In x;
                if (ph != null) x = ph.draw(s, w, r);
                else if (ks == null) x = toIn(w.gen(r, HcmtWorld.Split.TRAIN));
                else if (mode.equals("MIX")) x = toIn(w.gen(r, HcmtWorld.Split.TRAIN, ks[r.nextInt(ks.length)]));
                else if (mode.equals("CUM")) x = toIn(w.gen(r, HcmtWorld.Split.TRAIN, ks[r.nextInt(stage + 1)]));
                else if (mode.equals("SEQR") && stage > 0 && r.nextDouble() < 0.2) { List<Hcmt.In> bs = buffer.get(r.nextInt(stage)); x = bs.get(r.nextInt(bs.size())); }
                else { x = toIn(w.gen(r, HcmtWorld.Split.TRAIN, ks[stage])); if (mode.equals("SEQR") && stage + 1 < ks.length && buffer.get(stage).size() < BUF / (ks.length - 1)) buffer.get(stage).add(x); } // tampon : BUF/(étapes−1) épisodes stockés par étape antérieure
                b.add(x); } examples += b.size();
            if (m.cfg.seg1 == Hcmt.Seg.POLICY) m.policyStep(b, ex, r, 3e-3);
            m.step(b, r, 1e-3 * Math.min(1, (s + 1) / 100.0), comp); nb++;
            for (int u = 0; u < unf.length && u < frz.length; u++) if (Integer.parseInt(unf[u].trim()) == s + 1) { m.unfreeze(frz[u]); System.out.println("DEGEL maj=" + (s + 1) + " " + frz[u]); }
            if (saEvery > 0 && (s + 1) % saEvery == 0) System.out.println(HcmtStepAudit.audit(m, w, s + 1, 1e-3 * Math.min(1, (s + 2) / 100.0), 90000L + s)); // §9 : audit des pas sur un jumeau (n'affecte pas l'entraînement)
            if (gaEvery > 0 && (s + 1) % gaEvery == 0) System.out.println("maj=" + (s + 1) + " " + HcmtDiag2.gradAudit(m, w, new Random(777 + s), 16, gaGroups));
            for (String sa : System.getProperty("hcmt.saveAt", "").split(",")) if (!sa.isBlank() && Integer.parseInt(sa.trim()) == s + 1) try { String f = System.getProperty("hcmt.save") + ".maj" + (s + 1); m.saveParams(f); System.out.println("SAUVEGARDE_INTERMEDIAIRE maj=" + (s + 1) + " " + f); } catch (java.io.IOException ex3) { throw new RuntimeException(ex3); } // points de contrôle intermédiaires (audit J0), sans tirage aléatoire
            if ((s + 1) % every == 0 || s + 1 == upd) { StringBuilder sb = new StringBuilder("EVAL maj=" + (s + 1) + " exemples=" + examples);
                for (String k : HcmtWorld.KINDS) if (ks == null || Arrays.asList(ks).contains(k)) sb.append(" VAL/").append(k).append("=").append(Hcmt.f3(acc(m, w, HcmtWorld.Split.VAL, k, 150, 11 + k.length())));
                double[] d = diag(m, w, bg, 60, 13); sb.append(" | intra_mot=").append(Hcmt.f3(d[0])).append(" pred_concept=").append(Hcmt.f3(d[1])).append(" ref_bigramme=").append(Hcmt.f3(d[2])).append(" E_sd=").append(Hcmt.f3(d[3])).append(" E_cos=").append(Hcmt.f3(d[4])).append(" cible_sd=").append(Hcmt.f3(d[5])).append(" cible_cos=").append(Hcmt.f3(d[6]));
                if (!gelP.isEmpty()) { double dv = 0, dm = 0; for (int i = 0; i < gelP.size(); i++) { if (!m.frozen.contains(gelP.get(i))) continue; double[][] now = fr.rcrn.neural.ad.AdamState.save(gelP.get(i)), was = gelS.get(i); for (int k = 0; k < now[0].length; k++) { dv = Math.max(dv, Math.abs(now[0][k] - was[0][k])); dm = Math.max(dm, Math.max(Math.abs(now[1][k] - was[1][k]), Math.abs(now[2][k] - was[2][k]))); } }
                    sb.append(" | GEL_VERIF ecart_max_valeurs=").append(dv).append(" ecart_max_moments=").append(dm).append(" groupes_geles=").append(m.frozen.size()); }
                if (ph != null) sb.append(" | ").append(ph.report());
                sb.append(" | pertes"); for (int k = 0; k < comp.length; k++) if (comp[k] != 0) sb.append(" ").append(Hcmt.COMP[k]).append("=").append(Hcmt.f3(comp[k] / (16.0 * nb))); Arrays.fill(comp, 0); nb = 0; sb.append(" secs=").append((System.currentTimeMillis() - t0) / 1000); System.out.println(sb); }
            for (String fa : fullAt.split(",")) if (!fa.isBlank() && Integer.parseInt(fa.trim()) == s + 1) { String f = System.getProperty("hcmt.save", "hcmt") + ".maj" + (s + 1) + ".full"; HcmtCheckpoint.capture(m, a, s + 1, examples, nb, comp, r, ph, buffer, gelP, gelS).save(f); System.out.println("SAUVEGARDE_COMPLETE maj=" + (s + 1) + " " + f); }
            if (stopAt > 0 && s + 1 == stopAt) { System.out.println("ARRET_DEMANDE maj=" + stopAt); return; } }
        StringBuilder sb = new StringBuilder("FINAL_PAR_TYPE"); for (HcmtWorld.Split sp : HcmtWorld.Split.values()) for (String k : HcmtWorld.KINDS) { if (sp == HcmtWorld.Split.TEST_COMBOS && k.equals(HcmtWorld.ASSOC)) continue; sb.append(" ").append(sp).append("/").append(k).append("=").append(Hcmt.f3(acc(m, w, sp, k, 200, 31 + sp.ordinal() * 7 + k.length()))); } System.out.println(sb);
        double[] pr = probes(m, w, 300, 150); System.out.println("SONDES identite_forme=" + Hcmt.f3(pr[0]) + " identite_fonctionnelle_synonyme_retenu=" + Hcmt.f3(pr[1]));
        if (m.cfg.flat && m.cfg.treeAns) { Hcmt.Interv nt = new Hcmt.Interv(); nt.noTree = true; System.out.println("INTERVENTIONS baisse_VAL sans_TREE=" + Hcmt.f3(drop(m, w, nt, null, 300, 99))); }
        if (!m.cfg.flat) { Hcmt.Interv nz = new Hcmt.Interv(); nz.neutral = new boolean[m.cfg.levels]; Arrays.fill(nz.neutral, true); Hcmt.Interv kl = new Hcmt.Interv(); kl.keepOnlyLast = true;
            StringBuilder iv = new StringBuilder("INTERVENTIONS baisse_VAL"); iv.append(" neutralisation=").append(Hcmt.f3(drop(m, w, nz, null, 300, 99))).append(" seule_derniere_unite=").append(Hcmt.f3(drop(m, w, kl, null, 300, 99)));
            if (m.cfg.treeAns) { Hcmt.Interv nt = new Hcmt.Interv(); nt.noTree = true; iv.append(" sans_TREE=").append(Hcmt.f3(drop(m, w, nt, null, 300, 99))); }
            if (m.cfg.assoc) { Hcmt.Interv na = new Hcmt.Interv(); na.noAssoc = true; iv.append(" sans_assoc(ASSOC)=").append(Hcmt.f3(drop(m, w, na, HcmtWorld.ASSOC, 200, 98))); }
            if (m.cfg.td) { Hcmt.Interv nt = new Hcmt.Interv(); nt.noTd = true; iv.append(" sans_descendant=").append(Hcmt.f3(drop(m, w, nt, null, 300, 99))); }
            if (m.cfg.ctxProj) { Hcmt.Interv nc = new Hcmt.Interv(); nc.ctxOverride = -1; iv.append(" sans_projection_contexte(CTX)=").append(Hcmt.f3(drop(m, w, nc, HcmtWorld.CTX, 200, 97))); }
            System.out.println(iv); }
        double[] su = substitution(m, w, 200, 95); System.out.println("SUBSTITUTION(COMP) reponse_inchangee_synonyme=" + Hcmt.f3(su[0]) + " reponse_inchangee_autre_fonction=" + Hcmt.f3(su[1]) + " cos_E_synonymes=" + Hcmt.f3(su[2]) + " cos_E_autres=" + Hcmt.f3(su[3]));
        if (!m.cfg.flat) { Hcmt.Interv nz = new Hcmt.Interv(); nz.neutral = new boolean[m.cfg.levels]; Arrays.fill(nz.neutral, true); Random rc = new Random(94); int a0 = 0, b0 = 0; for (int i = 0; i < 200; i++) { HcmtWorld.Episode e = w.gen(rc, HcmtWorld.Split.TEST_COMBOS); Hcmt.In x = toIn(e); if (m.predictAns(x, null) == e.answer) a0++; if (m.predictAns(x, nz) == e.answer) b0++; } System.out.println("NOUVELLES_COMPOSITIONS(TEST_COMBOS) exact=" + Hcmt.f3(a0 / 200.0) + " baisse_neutralisation=" + Hcmt.f3((a0 - b0) / 200.0)); }
        System.out.println("CTX_COHERENCE_CONTREFACTUELLE=" + Hcmt.f3(ctxCoherence(m, w, 150, 96)));
        if (Boolean.getBoolean("hcmt.repdiag")) System.out.println(HcmtDiag2.repDiag(m, w, 300, 501));
        if (Boolean.getBoolean("hcmt.subst2")) System.out.println(HcmtSubst.subst(m, w, 200, 504));
        if (Boolean.getBoolean("hcmt.closuregen")) { System.out.println(HcmtClosureGen.run(m, w, 200, 505, true)); System.out.println(HcmtClosureGen.run(m, w, 200, 506, true, new String[] { HcmtWorld.COMP })); } // CLOSURE-GEN + partage du lexique entre tâches (J0)
        if (Boolean.getBoolean("hcmt.closure")) System.out.println(HcmtClosure.closure(m, w, 400, 503));
        if (Boolean.getBoolean("hcmt.p6diag")) System.out.println(HcmtDiag2.p6Diag(m, w, 400, 502));
        String save = System.getProperty("hcmt.save", ""); if (!save.isBlank()) try { m.saveParams(save); System.out.println("SAUVEGARDE " + save); } catch (java.io.IOException ex2) { throw new RuntimeException(ex2); }
        System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
