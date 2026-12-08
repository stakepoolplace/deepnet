package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-S2 : étapes S2–S5 après confirmation de S1 (PROTOCOL_V21_MLCS2_S2S5.md, brouillon PREREGISTRATION_V21_MLCS2.md). PRÉPARATION TECHNIQUE.
 * <p>Monde : Z6 (6 couleurs), 10 mots primitifs, 6 mots-fonctions. À CHAQUE épisode : couleur de chaque primitive et transformation affine x → ±x + b (mod 6) de chaque
 * mot-fonction tirées au hasard ; format de présentation tiré par épisode (F1 « w = c ; », F2 « c = w ; », F3 « w c ; », comme MLC-GEN2) ; ordre des démonstrations mélangé.
 * Toutes les fonctions présentes sont démontrées (2 démonstrations chacune ; celles qui ne servent pas à la requête jouent le rôle de règles distractrices). Les démonstrations
 * n'utilisent jamais un mot interrogé comme entrée (pas de copie de la réponse).
 * <p>Étapes : S1 (porte G0 : récupération seule), S2 (une transformation), S3 (deux, types TT/TR/RR), S4 (RT retenu, jamais entraîné), S5 (profondeur 2–3, deux requêtes,
 * parenthésages diversifiés de la composition — enseignement de TREE-01), S5x (profondeur 4, retenue). Le parenthésage est sémantiquement neutre (la composition est associative) :
 * il fait varier la STRUCTURE présentée, pas la réponse. Retenus (jamais à l'entraînement) : RT adjacent ; paires de transformations « retenues » (contrôle de mémorisation des
 * combinaisons) ; profondeur 4 ; peigne gauche à profondeur 3 ; démonstrations inversées (« w f » au lieu de « f w »).
 * <p>Modèle : tronc MLC-GEN2 (4 blocs, D = 64, 4 têtes) ; position REL (référence), ABS, NOPE (contrôles). Objectifs : M0 (réponse + observation du second élément de chaque
 * segment), M3 (M0 + objectifs intermédiaires MANUELS du concepteur — biais structurel explicite, référence diagnostique), AUX (supervision PRIVILÉGIÉE du résultat intermédiaire).
 */
public final class MlcS2 {
    static final int PAD = 0, BOS = 1, SEP = 2, QRY = 3, ANS = 4, EQ = 5, LP = 6, RP = 7, C0 = 8, NC = 6, W0 = 14, NW = 10, F0 = 24, NF = 6, VOC = 30, MAXPOS = 256, D = AbsNet.D;
    static final double W_OBS = 0.5, W_M3 = 0.5, W_AUX = 0.5;
    static int map(int m, int x) { int eps = (m % 2 == 0) ? 1 : -1, b = m / 2; return ((eps * x + b) % NC + NC) % NC; }
    static boolean isR(int m) { return m % 2 == 1; }
    static boolean isRT(int outer, int inner) { return isR(outer) && !isR(inner); }
    /** paires (externe, interne) RETENUES pour le contrôle de mémorisation des combinaisons (hors RT) : jamais adjacentes à l'entraînement. */
    static boolean heldPair(int outer, int inner) { return !isRT(outer, inner) && (outer * 12 + inner) % 7 == 3; }

    // ---------------------------------------------------------------- monde (étiquetage des jetons)
    final int[] wordTok = new int[NW], colTok = new int[NC], funTok = new int[NF]; final Map<Integer, Integer> colOf = new HashMap<>(); final Set<Integer> wordSet = new HashSet<>(), funSet = new HashSet<>();
    MlcS2(long world) { List<Integer> all = new ArrayList<>(); for (int i = 0; i < NC + NW + NF; i++) all.add(C0 + i); if (world > 0) Collections.shuffle(all, new Random(world * 7919 + 17));
        for (int i = 0; i < NC; i++) { colTok[i] = all.get(i); colOf.put(colTok[i], i); } for (int i = 0; i < NW; i++) { wordTok[i] = all.get(NC + i); wordSet.add(wordTok[i]); } for (int i = 0; i < NF; i++) { funTok[i] = all.get(NC + NW + i); funSet.add(funTok[i]); } }

    // ---------------------------------------------------------------- spécification d'épisode
    /** Options de tirage. stage : 1–5, 6 = S5x (profondeur 4), 7 = S3 paires retenues, 8 = S5 peigne gauche profondeur 3 (retenu). */
    static final class Opt { int stage, npMin = 3, npMax = 5, fmt = 0 /* 0 = tiré */, bracket = 0 /* 0 aléatoire, 1 plat, 2 peigne gauche, 3 peigne droit */, filler, distract, kvGap, offset; boolean train, demoInv, demoCol, queryCol; int nDemo = 2;
        Opt(int stage) { this.stage = stage; } Opt copy() { Opt o = new Opt(stage); o.nDemo = nDemo; o.demoCol = demoCol; o.queryCol = queryCol; o.npMin = npMin; o.npMax = npMax; o.fmt = fmt; o.bracket = bracket; o.filler = filler; o.distract = distract; o.kvGap = kvGap; o.offset = offset; o.train = train; o.demoInv = demoInv; return o; } }
    static final class Spec { int np, nf, fmt, filler, distract, kvGap, offset; boolean demoInv, demoCol, queryCol; int nd = 2; int[] pw, pc, fw, fm, chain, qws; int[][] demo; int[] demoOrder; List<int[]> templates = new ArrayList<>();
        Spec copy() { Spec s = new Spec(); s.nd = nd; s.demoCol = demoCol; s.queryCol = queryCol; s.np = np; s.nf = nf; s.fmt = fmt; s.filler = filler; s.distract = distract; s.kvGap = kvGap; s.offset = offset; s.demoInv = demoInv; s.pw = pw.clone(); s.pc = pc.clone(); s.fw = fw.clone(); s.fm = fm.clone(); s.chain = chain.clone(); s.qws = qws.clone(); s.demo = new int[nf][]; for (int f = 0; f < nf; f++) s.demo[f] = demo[f].clone(); s.demoOrder = demoOrder.clone(); for (int[] t : templates) s.templates.add(t.clone()); return s; } }
    static int depthOf(int stage) { switch (stage) { case 1: return 0; case 2: return 1; case 3: case 4: case 7: return 2; case 6: return 4; case 8: return 3; case 9: case 10: case 11: return 1; default: return -1; } }

    /** parenthésage : gabarit sur les éléments 0..d (0..d−1 = fonctions externe → interne, d = mot) ; −1 = « ( », −2 = « ) ». */
    static void tree(int lo, int hi, boolean root, int mode, Random r, List<Integer> out) { if (lo == hi) { out.add(lo); return; } int split;
        if (mode == 1) { for (int i = lo; i <= hi; i++) out.add(i); return; } else if (mode == 2) split = hi - 1; else if (mode == 3) split = lo; else split = lo + r.nextInt(hi - lo);
        if (!root) out.add(-1); tree(lo, split, false, mode, r, out); tree(split + 1, hi, false, mode, r, out); if (!root) out.add(-2); }
    static int[] bracket(int d, int mode, Random r) { List<Integer> o = new ArrayList<>(); if (mode == 0 && r.nextInt(3) == 0) mode = 1; tree(0, d, true, mode, r, o); return o.stream().mapToInt(i -> i).toArray(); }
    static boolean isLeftComb3(int[] t) { if (t.length == 0) return false; int d = 0; for (int x : t) d = Math.max(d, x); if (d != 3) return false; List<Integer> o = new ArrayList<>(); tree(0, 3, true, 2, null, o); return Arrays.equals(t, o.stream().mapToInt(i -> i).toArray()); }

    static int answerOf(Spec s, int qw) { int v = s.pc[qw]; for (int k = s.chain.length - 1; k >= 0; k--) v = map(s.fm[s.chain[k]], v); return v; }
    static int intermediateOf(Spec s, int qw) { int v = s.pc[qw]; if (s.chain.length > 0) v = map(s.fm[s.chain[s.chain.length - 1]], v); return v; }
    /** réponse unique pour chaque mot interrogé, en énumérant toutes les transformations cohérentes avec les démonstrations. */
    static boolean unique(Spec s) { int[][] cons = new int[s.nf][]; for (int f = 0; f < s.nf; f++) { List<Integer> c = new ArrayList<>(); for (int m = 0; m < 12; m++) { boolean ok = true; for (int a : s.demo[f]) if (map(m, s.pc[a]) != map(s.fm[f], s.pc[a])) ok = false; if (ok) c.add(m); } cons[f] = c.stream().mapToInt(i -> i).toArray(); }
        for (int q : s.qws) { Set<Integer> res = new HashSet<>(); enumerate(s.pc[q], s.chain, s.chain.length - 1, cons, res); if (res.size() != 1) return false; } return true; }
    static void enumerate(int c, int[] chain, int k, int[][] cons, Set<Integer> res) { if (k < 0) { res.add(c); return; } for (int m : cons[chain[k]]) enumerate(map(m, c), chain, k - 1, cons, res); }
    static boolean trainAllowed(Spec s) { int d = s.chain.length; if (d > 3 || s.demoInv) return false; for (int k = 0; k + 1 < d; k++) { int o = s.fm[s.chain[k]], i = s.fm[s.chain[k + 1]]; if (isRT(o, i) || heldPair(o, i)) return false; } for (int[] t : s.templates) if (isLeftComb3(t)) return false; return true; }

    static Spec tryGen(Random r, Opt o) { int st = o.stage; int d = st == 5 ? 2 + r.nextInt(2) : depthOf(st); int nq = st == 5 ? 2 : 1;
        Spec s = new Spec(); s.np = o.npMin + r.nextInt(o.npMax - o.npMin + 1); if (s.np < nq + 2) return null; s.fmt = o.fmt > 0 ? o.fmt : 1 + r.nextInt(3); s.filler = o.filler; s.distract = o.distract; s.kvGap = o.kvGap; s.offset = o.offset; s.demoInv = o.demoInv; s.demoCol = o.demoCol || st == 9 || st == 11; s.queryCol = o.queryCol || st == 9 || st == 10; s.nd = o.nDemo;
        List<Integer> ws = new ArrayList<>(); for (int i = 0; i < NW; i++) ws.add(i); Collections.shuffle(ws, r); s.pw = new int[s.np]; s.pc = new int[s.np]; for (int i = 0; i < s.np; i++) { s.pw[i] = ws.get(i); s.pc[i] = r.nextInt(NC); }
        s.nf = d == 0 ? 0 : (st == 2 || st >= 9) ? 1 + r.nextInt(2) : st == 5 || st == 6 || st == 8 ? Math.min(NF, 3 + r.nextInt(3)) : 2 + r.nextInt(2);
        List<Integer> fs = new ArrayList<>(); for (int i = 0; i < NF; i++) fs.add(i); Collections.shuffle(fs, r); s.fw = new int[s.nf]; s.fm = new int[s.nf]; for (int i = 0; i < s.nf; i++) { s.fw[i] = fs.get(i); s.fm[i] = r.nextInt(12); }
        s.chain = new int[d]; for (int k = 0; k < d; k++) s.chain[k] = r.nextInt(s.nf);
        if (d >= 2) { Set<Integer> u = new HashSet<>(); for (int c : s.chain) u.add(c); if (u.size() < 2 && s.nf >= 2) return null; }
        for (int k = 0; k + 1 < d; k++) { int a = s.fm[s.chain[k]], b = s.fm[s.chain[k + 1]];
            if (st == 4) { if (!isRT(a, b)) return null; } else if (st == 7) { if (!heldPair(a, b)) return null; } else if (isRT(a, b) || heldPair(a, b)) return null; }
        // requêtes : mots distincts ; démonstrations : 2 entrées de couleurs distinctes, jamais un mot interrogé
        List<Integer> idx = new ArrayList<>(); for (int i = 0; i < s.np; i++) idx.add(i); Collections.shuffle(idx, r); s.qws = new int[nq]; for (int q = 0; q < nq; q++) s.qws[q] = idx.get(q);
        Set<Integer> qset = new HashSet<>(); for (int q : s.qws) qset.add(q); List<Integer> cand = new ArrayList<>(); for (int i = 0; i < s.np; i++) if (!qset.contains(i)) cand.add(i);
        s.demo = new int[s.nf][]; for (int f = 0; f < s.nf; f++) { if (s.nd == 2) { int a = cand.get(r.nextInt(cand.size())), b = cand.get(r.nextInt(cand.size())); if (s.pc[a] == s.pc[b]) return null; s.demo[f] = new int[] { a, b }; }
            else { int[] dm = new int[s.nd]; Set<Integer> cs = new HashSet<>(); for (int k = 0; k < s.nd; k++) { dm[k] = cand.get(r.nextInt(cand.size())); if (!cs.add(s.pc[dm[k]])) return null; } s.demo[f] = dm; } }
        List<Integer> dord = new ArrayList<>(); for (int f = 0; f < s.nf; f++) for (int k = 0; k < s.nd; k++) dord.add(f * s.nd + k); Collections.shuffle(dord, r); s.demoOrder = dord.stream().mapToInt(i -> i).toArray();
        for (int q = 0; q < nq; q++) { int mode = st == 8 ? 2 : st == 5 || st == 6 ? o.bracket : (o.bracket == 0 ? 1 : o.bracket); s.templates.add(d == 0 ? new int[] { 0 } : bracket(d, mode, r)); }
        if (st == 8 && !isLeftComb3(s.templates.get(0))) return null;
        if (o.train && !trainAllowed(s)) return null;
        if (!unique(s)) return null; return s; }
    static Spec gen(Random r, Opt o) { for (int g = 0; g < 100000; g++) { Spec s = tryGen(r, o); if (s != null) return s; } throw new IllegalStateException("générateur : aucun épisode pour S" + o.stage); }

    // ---------------------------------------------------------------- rendu
    static final class Ep { int[] tok; int[] predPos, ans; int aux = -1; int offset; List<Integer> fnPos = new ArrayList<>(), fnM = new ArrayList<>(), x4Pos = new ArrayList<>(); boolean matched; List<int[]> segs = new ArrayList<>(); /* positions de contenu d'un segment (paire / démonstration) */ }
    Ep render(Spec s) { List<Integer> t = new ArrayList<>(); Ep e = new Ep(); t.add(BOS); int F = s.fmt;
        for (int i = 0; i < s.np; i++) { int w = wordTok[s.pw[i]], c = colTok[s.pc[i]]; int[] seg = new int[2];
            if (F == 2) { seg[0] = t.size(); t.add(c); gap(t, s.kvGap); t.add(EQ); seg[1] = t.size(); t.add(w); } else { seg[0] = t.size(); t.add(w); gap(t, s.kvGap); if (F == 1) t.add(EQ); seg[1] = t.size(); t.add(c); }
            t.add(SEP); gap(t, s.distract); e.segs.add(seg); }
        int[] seenF = new int[Math.max(1, s.nf)];
        for (int dd : s.demoOrder) { int f = dd / s.nd, a = s.demo[f][dd % s.nd]; int fx = funTok[s.fw[f]], w = s.demoCol ? colTok[s.pc[a]] : wordTok[s.pw[a]], out = colTok[map(s.fm[f], s.pc[a])]; int x1 = s.demoInv ? w : fx, x2 = s.demoInv ? fx : w; int p0, p1;
            if (F == 2) { p0 = t.size(); t.add(out); t.add(EQ); t.add(x1); p1 = t.size(); t.add(x2); } else { p0 = t.size(); t.add(x1); t.add(x2); if (F == 1) t.add(EQ); p1 = t.size(); t.add(out); }
            if (F != 2 && seenF[f] > 0) e.x4Pos.add(p1); seenF[f]++; // X4 : sortie d'une démonstration non première de sa fonction, prédite depuis ce qui précède (conséquence observable)
            t.add(SEP); gap(t, s.distract); e.segs.add(new int[] { p0, p1 }); }
        gap(t, s.filler); int nq = s.qws.length; e.predPos = new int[nq]; e.ans = new int[nq];
        for (int q = 0; q < nq; q++) { t.add(QRY); int d = s.chain.length; for (int x : s.templates.get(q)) { if (x >= 0 && x < d) { e.fnPos.add(t.size()); e.fnM.add(s.fm[s.chain[x]]); } t.add(x == -1 ? LP : x == -2 ? RP : x == d ? (s.queryCol ? colTok[s.pc[s.qws[q]]] : wordTok[s.pw[s.qws[q]]]) : funTok[s.fw[s.chain[x]]]);
                if (x >= 0 && x < d && xmode.equals("X1")) t.add(TR0 + s.fm[s.chain[x]]); } /* X1 : transformation exacte fournie (oracle, privilégié) */ t.add(ANS); e.predPos[q] = t.size() - 1; e.ans[q] = colTok[answerOf(s, s.qws[q])]; if (q + 1 < nq) t.add(e.ans[q]); }
        e.tok = t.stream().mapToInt(i -> i).toArray(); e.offset = s.offset; if (s.chain.length > 0) { int f0 = s.chain[s.chain.length - 1], q0 = s.pc[s.qws[0]]; for (int dm : s.demo[f0]) if (s.pc[dm] == q0) e.matched = true; } if (s.chain.length > 0) e.aux = colTok[intermediateOf(s, s.qws[0])]; return e; }
    static void gap(List<Integer> t, int n) { for (int i = 0; i < n; i++) t.add(SEP); }

    /** Solveur symbolique INDÉPENDANT : relit les jetons (et le lexique du monde : classes de jetons), déduit le format de chaque segment, énumère les transformations cohérentes. */
    int[] solve(int[] tok) { Map<Integer, Integer> col = new HashMap<>(); Map<Integer, List<int[]>> demos = new HashMap<>(); int i = 1; List<Integer> seg = new ArrayList<>(); Boolean outFirst = null;
        while (tok[i] != QRY) { if (tok[i] == SEP) { if (seg.size() >= 2) { Integer f = null; for (int x : seg) if (funSet.contains(x)) f = x;
                    if (f == null) { int w = wordSet.contains(seg.get(0)) ? seg.get(0) : seg.get(1), c = wordSet.contains(seg.get(0)) ? seg.get(1) : seg.get(0); if (outFirst == null) outFirst = !wordSet.contains(seg.get(0)); col.put(w, colOf.get(c)); }
                    else { // démonstration : sortie = premier élément (format F2) ou dernier ; entrée = l'autre élément non fonction (mot → couleur associée ; couleur explicite)
                        boolean of = outFirst != null && outFirst; int out = of ? seg.get(0) : seg.get(seg.size() - 1); int in = -1; for (int k = 0; k < seg.size(); k++) { int x = seg.get(k); if (x == f || k == (of ? 0 : seg.size() - 1)) continue; in = x; }
                        int ic = wordSet.contains(in) ? col.get(in) : colOf.get(in); demos.computeIfAbsent(f, z -> new ArrayList<>()).add(new int[] { ic, colOf.get(out) }); } seg.clear(); } } else if (tok[i] != EQ) seg.add(tok[i]); i++; }
        List<Integer> out = new ArrayList<>();
        while (i < tok.length) { if (tok[i] != QRY) { i++; continue; } i++; List<Integer> fchain = new ArrayList<>(); Integer v = null; while (tok[i] != ANS) { if (funSet.contains(tok[i])) fchain.add(tok[i]); else if (wordSet.contains(tok[i])) v = col.get(tok[i]); else if (colOf.containsKey(tok[i])) v = colOf.get(tok[i]); i++; }
            Set<Integer> res = new HashSet<>(); rec(v, fchain, fchain.size() - 1, demos, col, res); if (res.size() != 1) return null; out.add(colTok[res.iterator().next()]); i++; }
        return out.stream().mapToInt(x -> x).toArray(); }
    static void rec(int c, List<Integer> fc, int k, Map<Integer, List<int[]>> demos, Map<Integer, Integer> col, Set<Integer> res) { if (k < 0) { res.add(c); return; } for (int m = 0; m < 12; m++) { boolean ok = true; for (int[] dm : demos.get(fc.get(k))) if (map(m, dm[0]) != dm[1]) ok = false; if (ok) rec(map(m, c), fc, k - 1, demos, col, res); } }

    // ---------------------------------------------------------------- modèle (tronc MLC-GEN2)
    /** Conditions X (addendum A2 ; distinctes des étapes S3–S5) : X0 générique (M0/M3 inchangés) ; X1 transformation exacte fournie dans la requête (jeton TR, oracle privilégié) ;
     *  X2 argument exact fourni (requête en couleur, oracle privilégié) ; X3 supervision de l'identification (tête auxM : transformation de chaque fonction de la requête, annotation privilégiée) ;
     *  X4 conséquences observables (sortie des démonstrations non premières de leur fonction, poids W_X4, non privilégié) ; X5 démonstrations supplémentaires (3 par fonction) ;
     *  X6 curriculum cumulatif identification → application (régime CUMX). */
    String xmode = "X0"; double xFrac = 0; int vocab = VOC; static final int TR0 = VOC; static final double W_X3 = 0.5, W_X4 = 2.0; Linear auxM;
    String pos, obj; boolean auxPriv; final ParamStore ps = new ParamStore(); Embedding tok, pe; MlcGen2.Blk[] blk; Linear out, aux, auxI; // non finals : le constructeur « monde seul » sert au solveur et aux contrôles
    MlcS2(long world, String pos, String obj, boolean auxPriv, long seed) { this(world, pos, obj, auxPriv, seed, "X0"); }
    MlcS2(long world, String pos, String obj, boolean auxPriv, long seed, String xmode) { this(world); this.pos = pos; this.obj = obj; this.auxPriv = auxPriv; this.xmode = xmode; vocab = xmode.equals("X1") ? VOC + 12 : VOC;
        Random r = new Random(seed * 131 + 11); tok = new Embedding(ps, "tok", vocab, D, r); pe = new Embedding(pos.equals("ABS") ? ps : new ParamStore(), "pos", MAXPOS, D, r);
        blk = new MlcGen2.Blk[4]; for (int i = 0; i < 4; i++) blk[i] = new MlcGen2.Blk(ps, "b" + i, pos.equals("REL"), r); out = new Linear(ps, "out", D, vocab, r); aux = new Linear(ps, "aux", D, vocab, r); auxI = new Linear(auxPriv ? ps : new ParamStore(), "auxI", D, vocab, r);
        auxM = new Linear(xmode.startsWith("X3") ? ps : new ParamStore(), "auxM", D, 12, r); } // créé en dernier : n'altère pas l'initialisation des autres paramètres
    Mat hidden(Ep e) { int n = e.tok.length; Mat x = tok.lookup(e.tok); if (pos.equals("ABS")) { int[] p = new int[n]; for (int i = 0; i < n; i++) p[i] = Math.min(MAXPOS - 1, e.offset + i); x = Ops.add(x, pe.lookup(p)); }
        double[][] mk = AbsNet.causal(n); double[][][] rf = pos.equals("REL") ? MlcGen2.relFeatures(n) : null; for (MlcGen2.Blk b : blk) x = b.fwd(x, mk, rf); return x; }
    /** états de chaque couche : [0] plongements (+ position ABS), [k] après le bloc k. */
    Mat[] hiddenAll(Ep e) { int n = e.tok.length; Mat x = tok.lookup(e.tok); if (pos.equals("ABS")) { int[] p = new int[n]; for (int i = 0; i < n; i++) p[i] = Math.min(MAXPOS - 1, e.offset + i); x = Ops.add(x, pe.lookup(p)); }
        double[][] mk = AbsNet.causal(n); double[][][] rf = pos.equals("REL") ? MlcGen2.relFeatures(n) : null; Mat[] o = new Mat[blk.length + 1]; o[0] = x; for (int k = 0; k < blk.length; k++) { x = blk[k].fwd(x, mk, rf); o[k + 1] = x; } return o; }
    static int[] ia(List<Integer> l) { return l.stream().mapToInt(i -> i).toArray(); }
    Mat loss(Ep e) { Mat h = hidden(e); Mat l = Ops.crossEntropyRows(out.forward(Ops.gatherRows(h, e.predPos)), e.ans);
        List<Integer> oP = new ArrayList<>(), oT = new ArrayList<>(), aP = new ArrayList<>(), aT = new ArrayList<>(); for (int[] sg : e.segs) { oP.add(sg[1] - 1); oT.add(e.tok[sg[1]]); aP.add(sg[1]); aT.add(e.tok[sg[0]]); }
        l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(out.forward(Ops.gatherRows(h, ia(oP))), ia(oT)), W_OBS));
        if (obj.equals("M3")) { for (int p : e.predPos) { aP.add(p); aT.add(e.tok[p - 1] == RP ? lastWord(e.tok, p) : e.tok[p - 1]); } l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(aux.forward(Ops.gatherRows(h, ia(aP))), ia(aT)), W_M3)); }
        if (xmode.startsWith("X3") && !e.fnPos.isEmpty()) { double w = xmode.equals("X3D") ? W_X3 * x3dFactor(xFrac) : W_X3; if (w > 0) l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(auxM.forward(Ops.gatherRows(h, ia(e.fnPos))), ia(e.fnM)), w)); } // X3D : aide décroissante, nulle après 50 % du budget
        if (xmode.equals("X4") && !e.x4Pos.isEmpty()) { List<Integer> pp = new ArrayList<>(), tt = new ArrayList<>(); for (int p : e.x4Pos) { pp.add(p - 1); tt.add(e.tok[p]); } l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(out.forward(Ops.gatherRows(h, ia(pp))), ia(tt)), W_X4)); }
        if (auxPriv && e.aux >= 0) l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(auxI.forward(Ops.sliceRows(h, e.predPos[0], e.predPos[0] + 1)), new int[] { e.aux }), W_AUX)); return l; }
    int lastWord(int[] t, int p) { for (int i = p - 1; i >= 0; i--) if (wordSet.contains(t[i])) return t[i]; return PAD; }
    int[] predict(Ep e) { Tape.reset(); Mat lg = out.forward(Ops.gatherRows(hidden(e), e.predPos)); int[] o = new int[e.predPos.length]; for (int q = 0; q < o.length; q++) o[q] = MlcS1Rep.argmax(lg, q); return o; }

    // ---------------------------------------------------------------- entraînement
    static final int[] JOINT_STAGES = { 1, 2, 3, 5 };
    /** régime : JOINT (étapes {1,2,3,5} uniformes) ; CUM (cumulatif : S1 → +S2 → +S3 → +S5 ; les étapes antérieures restent présentes). Mêmes mises à jour et lots. */
    /** régimes de la phase de développement S2 (addendum A1) : S12 = étapes {1, 2} uniformes ; D9/D10/D11 = sous-tâche diagnostique seule (9 : démonstrations et requête en couleurs
     *  explicites ; 10 : démonstrations par mots, requête en couleur ; 11 : démonstrations en couleurs, requête par mot). */
    static int drawStage(Random r, String reg, int st, int upd) { if (reg.equals("JOINT")) return JOINT_STAGES[r.nextInt(4)]; if (reg.equals("S12")) return 1 + r.nextInt(2); if (reg.equals("CUMX")) { double f = st / (double) upd; int[] pool = f < 0.3 ? new int[] { 9 } : f < 0.6 ? new int[] { 9, 11 } : new int[] { 9, 11, 1, 2 }; return pool[r.nextInt(pool.length)]; } if (reg.startsWith("D")) return Integer.parseInt(reg.substring(1)); double f = st / (double) upd; int k = f < 0.15 ? 1 : f < 0.35 ? 2 : f < 0.6 ? 3 : 4; return JOINT_STAGES[r.nextInt(k)]; }
    /** options de tirage imposées par la condition X (entraînement et évaluation « dans la condition »). */
    Opt xopt(Opt o) { if (xmode.equals("X2") && o.stage == 2) o.queryCol = true; if (xmode.equals("X5")) o.nDemo = 3; return o; }
    /** {toutes, appariées, non appariées} : appariée = la couleur interrogée est l'entrée d'une démonstration de la fonction (raccourci de copie, NOTE_IDENTIFIABILITE_S2). */
    double[] accSplit(Opt o, int N, long seed) { Random r = new Random(seed); int ok = 0, nm = 0, okm = 0; for (int i = 0; i < N; i++) { Ep e = render(gen(r, o)); boolean c = Arrays.equals(predict(e), e.ans); if (c) ok++; if (e.matched) { nm++; if (c) okm++; } }
        return new double[] { ok / (double) N, nm == 0 ? Double.NaN : okm / (double) nm, N - nm == 0 ? Double.NaN : (ok - okm) / (double) (N - nm) }; }
    double accStage(Opt o, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { Ep e = render(gen(r, o)); if (e.tok.length + e.offset > MAXPOS) return Double.NaN; if (Arrays.equals(predict(e), e.ans)) ok++; } return (double) ok / N; }
    /** {maîtrise stable, première} : S1, S2, S3 ≥ 0,95 (200 épisodes chacun), stable = deux évaluations consécutives. */
    int diagEvery = 0;
    /** X3D (addendum A4) : facteur de l'aide = 1 avant la fraction mlcs2.x3d.full, décroissance linéaire jusqu'à 0 à mlcs2.x3d.zero, 0 ensuite. Défauts (0 ; 0,5) = définition de l'addendum A3. */
    static double x3dFull = Double.parseDouble(System.getProperty("mlcs2.x3d.full", "0")), x3dZero = Double.parseDouble(System.getProperty("mlcs2.x3d.zero", "0.5"));
    static double x3dFactor(double f) { if (f < x3dFull) return 1; if (f >= x3dZero) return 0; return (x3dZero - f) / (x3dZero - x3dFull); }
    int[] train(int upd, String reg, long seed, int every, boolean earlyStop, double[] lossTrace) { Random r = new Random(seed * 104729L + 9); int first = -1, stable = -1, streak = 0;
        if (diagEvery > 0) System.out.print(MlcS2Diag.diag(this, 0));
        for (int st = 0; st < upd; st++) { xFrac = st / (double) upd; ps.zeroGrad(); double ls = 0; for (int b = 0; b < 32; b++) { Opt o = xopt(new Opt(drawStage(r, reg, st, upd))); o.train = true; Tape.reset(); Mat l = loss(render(gen(r, o))); ls += l.get(0, 0); Tape.backward(l); }
            if (lossTrace != null && st < lossTrace.length) lossTrace[st] = ls / 32; ps.scaleGrad(1.0 / 32); ps.clipGlobalNorm(1.0); if (!ps.allFinite()) throw new IllegalStateException("non fini"); ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0));
            if (diagEvery > 0 && (st + 1) % diagEvery == 0) System.out.print(MlcS2Diag.diag(this, st + 1));
            if (every > 0 && (st + 1) % every == 0 && !reg.equals("JOINT") && !reg.equals("CUM")) { boolean ok; String msg;
                if (reg.equals("S12")) { double a1 = accStage(new Opt(1), 200, 101), a2 = accStage(new Opt(2), 200, 102); ok = a1 >= 0.95 && a2 >= 0.95; msg = String.format(Locale.US, "S1=%.3f S2=%.3f", a1, a2); }
                else if (reg.equals("CUMX")) { double a1 = accStage(new Opt(1), 200, 101), a2 = accStage(new Opt(2), 200, 102); double[] a9 = accSplit(new Opt(9), 200, 109); ok = a1 >= 0.95 && a2 >= 0.95; msg = String.format(Locale.US, "S1=%.3f S2=%.3f D9=%.3f", a1, a2, a9[0]); }
                else { int k = Integer.parseInt(reg.substring(1)); double[] as = accSplit(xopt(new Opt(k)), 200, 100 + k); double ak = as[0]; ok = ak >= 0.95; msg = String.format(Locale.US, "S%d=%.3f apparie=%.3f non_apparie=%.3f", k, ak, as[1], as[2]);
                    if (!xmode.equals("X0")) { double[] std = accSplit(new Opt(k), 200, 200 + k); msg += String.format(Locale.US, " standard(2_demos,sans_aide)=%.3f non_apparie=%.3f", std[0], std[2]); } }
                if (ok) { if (first < 0) first = st + 1; streak++; if (streak == 2 && stable < 0) stable = st + 1 - every; } else streak = 0;
                System.out.printf(Locale.US, "ACC upd=%d %s perte=%.4f%n", st + 1, msg, ls / 32); if (earlyStop && stable > 0) break; continue; }
            if (every > 0 && (st + 1) % every == 0) { double a1 = accStage(new Opt(1), 200, 101), a2 = accStage(new Opt(2), 200, 102), a3 = accStage(new Opt(3), 200, 103); boolean ok = a1 >= 0.95 && a2 >= 0.95 && a3 >= 0.95;
                if (ok) { if (first < 0) first = st + 1; streak++; if (streak == 2 && stable < 0) stable = st + 1 - every; } else streak = 0;
                System.out.printf(Locale.US, "ACC upd=%d S1=%.3f S2=%.3f S3=%.3f perte=%.4f%n", st + 1, a1, a2, a3, ls / 32); if (earlyStop && stable > 0) break; } } return new int[] { stable, first }; }

    // ---------------------------------------------------------------- contrôles et références
    /** P1 (S2) : démonstrations de la fonction interrogée remplacées par celles d'une autre transformation (réponse différente, unique). Retour {exactitude d'origine, suit la nouvelle, conjoint}. */
    double[] p1(int N, long seed) { Random r = new Random(seed); int o0 = 0, f1 = 0, both = 0, n = 0; while (n < N) { Spec s = gen(r, new Opt(2)); Spec c = cfP1(s, r); if (c == null) continue; n++; Ep e = render(s), ec = render(c); boolean a = Arrays.equals(predict(e), e.ans), b = Arrays.equals(predict(ec), ec.ans); if (a) o0++; if (b) f1++; if (a && b) both++; } return new double[] { o0 / (double) N, f1 / (double) N, both / (double) N }; }
    static Spec cfP1(Spec s, Random r) { int f = s.chain[0]; int a0 = answerOf(s, s.qws[0]); List<Integer> ms = new ArrayList<>(); for (int m = 0; m < 12; m++) ms.add(m); Collections.shuffle(ms, r);
        for (int m : ms) { if (m == s.fm[f]) continue; Spec c = s.copy(); c.fm[f] = m; if (answerOf(c, c.qws[0]) == a0 || !unique(c)) continue; return c; } return null; }
    /** P2 (S3) : ordre des deux fonctions échangé. kind 0 : RR (deux ordres entraînés) ; kind 1 : TR → RT (l'ordre échangé est retenu). */
    double[] p2(int kind, int N, long seed) { Random r = new Random(seed); int o0 = 0, f1 = 0, both = 0, n = 0, guard = 0; while (n < N && guard++ < 200000) { Spec s = gen(r, new Opt(3)); int a = s.fm[s.chain[0]], b = s.fm[s.chain[1]]; boolean okKind = kind == 0 ? isR(a) && isR(b) : !isR(a) && isR(b); if (!okKind) continue; Spec c = cfP2(s); if (c == null) continue; n++;
            Ep e = render(s), ec = render(c); boolean x = Arrays.equals(predict(e), e.ans), y = Arrays.equals(predict(ec), ec.ans); if (x) o0++; if (y) f1++; if (x && y) both++; } return n == 0 ? new double[] { Double.NaN, Double.NaN, Double.NaN } : new double[] { o0 / (double) n, f1 / (double) n, both / (double) n }; }
    static Spec cfP2(Spec s) { Spec c = s.copy(); int t = c.chain[0]; c.chain[0] = c.chain[1]; c.chain[1] = t; if (answerOf(c, c.qws[0]) == answerOf(s, s.qws[0]) || !unique(c)) return null; return c; }
    /** références simples (révèlent les raccourcis) : hasard, majorité, copie de la couleur du mot interrogé, copie de la dernière paire, copie de la sortie de la dernière démonstration de la fonction externe, solveur. */
    String references(Opt o, int N, long seed) { Random r = new Random(seed); int copyW = 0, lastP = 0, lastD = 0, solv = 0; int[] cnt = new int[NC]; List<Spec> ss = new ArrayList<>(); for (int i = 0; i < N; i++) ss.add(gen(r, o)); for (Spec s : ss) cnt[answerOf(s, s.qws[0])]++; int mj = 0; for (int c = 1; c < NC; c++) if (cnt[c] > cnt[mj]) mj = c;
        for (Spec s : ss) { int a = answerOf(s, s.qws[0]); if (s.pc[s.qws[0]] == a) copyW++; if (s.pc[s.np - 1] == a) lastP++; if (s.chain.length > 0) { int f = s.chain[0], last = -1; for (int dd : s.demoOrder) if (dd / s.nd == f) last = map(s.fm[f], s.pc[s.demo[f][dd % s.nd]]); if (last == a) lastD++; }
            Ep e = render(s); int[] so = solve(e.tok); if (so != null && Arrays.equals(so, e.ans)) solv++; }
        return String.format(Locale.US, "REF S%d hasard=%.3f majorite=%.3f copie_couleur_mot=%.3f copie_derniere_paire=%.3f copie_derniere_demo=%.3f solveur=%.3f", o.stage, 1.0 / NC, cnt[mj] / (double) N, copyW / (double) N, lastP / (double) N, lastD / (double) N, solv / (double) N); }

    static String f3(double x) { return Double.isNaN(x) ? "NA" : String.format(Locale.US, "%.3f", x); }
    String grid(int N) { StringBuilder sb = new StringBuilder();
        sb.append("ETAPES"); for (int st : new int[] { 1, 2, 3, 4, 5, 6 }) sb.append(" ").append(st == 6 ? "S5x" : "S" + st).append("=").append(f3(accStage(new Opt(st), N, 500 + st))); sb.append('\n');
        sb.append("MEMORISATION S3_paires_retenues=").append(f3(accStage(new Opt(7), N, 507))).append(" S3_vues=").append(f3(accStage(new Opt(3), N, 503))).append('\n');
        sb.append("STRUCTURE S5"); String[] bn = { "aleatoire", "plat", "peigne_gauche", "peigne_droit" }; for (int b = 0; b < 4; b++) { Opt o = new Opt(5); o.bracket = b; sb.append(" ").append(bn[b]).append("=").append(f3(accStage(o, N, 520 + b))); } sb.append(" peigne_gauche_prof3_retenu=").append(f3(accStage(new Opt(8), N, 528))).append('\n');
        sb.append("FORMATS S2"); for (int f = 1; f <= 3; f++) { Opt o = new Opt(2); o.fmt = f; sb.append(" F").append(f).append("=").append(f3(accStage(o, N, 530 + f))); } { Opt o = new Opt(2); o.demoInv = true; sb.append(" demos_inversees_retenues=").append(f3(accStage(o, N, 534))); } sb.append('\n');
        double[] a = p1(N, 540); sb.append("P1_S2 origine=").append(f3(a[0])).append(" suit_nouvelle=").append(f3(a[1])).append(" coherence_conjointe=").append(f3(a[2])).append('\n');
        double[] b = p2(0, N, 541), c = p2(1, N, 542); sb.append("P2_S3 RR: origine=").append(f3(b[0])).append(" ordre_echange=").append(f3(b[1])).append(" coherence_conjointe=").append(f3(b[2])).append(" | TR->RT: origine=").append(f3(c[0])).append(" ordre_echange=").append(f3(c[1])).append(" coherence_conjointe=").append(f3(c[2])).append('\n');
        for (int st : new int[] { 2, 3 }) { sb.append("P5_S").append(st); String[] nm = { "base", "decalage16", "decalage32", "intercalaires8", "distracteurs1", "cle_valeur2" }; for (int k = 0; k < 6; k++) { Opt o = new Opt(st); if (k == 1) o.offset = 16; if (k == 2) o.offset = 32; if (k == 3) o.filler = 8; if (k == 4) o.distract = 1; if (k == 5) o.kvGap = 2; sb.append(" ").append(nm[k]).append("=").append(f3(accStage(o, N, 550 + st * 10 + k))); } sb.append('\n'); }
        sb.append("NP_INEDIT_S2"); for (int np = 6; np <= 8; np++) { Opt o = new Opt(2); o.npMin = np; o.npMax = np; sb.append(" np").append(np).append("=").append(f3(accStage(o, N, 580 + np))); } sb.append('\n');
        for (int st : new int[] { 2, 3, 4, 5, 6 }) sb.append(references(new Opt(st), N, 590 + st)).append('\n'); return sb.toString(); }

    /** usage : MlcS2 <REL|ABS|NOPE> <M0|M3> <aux 0|1> <JOINT|CUM> <monde> <graine> <maj> [dev|tech] (tech : essai technique, grille réduite à 40 épisodes, non interprétable) */
    public static void main(String[] a) { String pos = a[0], obj = a[1]; boolean ax = a[2].equals("1"); String reg = a[3]; long world = Long.parseLong(a[4]), seed = Long.parseLong(a[5]); int upd = Integer.parseInt(a[6]); boolean devFull = a.length > 7 && a[7].equals("devfull"), dev = a.length > 7 && (a[7].equals("dev") || devFull), tech = a.length > 7 && a[7].equals("tech"); long t0 = System.currentTimeMillis();
        MlcS2 m = new MlcS2(world, pos, obj, ax, seed, a.length > 9 ? a[9] : "X0"); if (a.length > 8) m.diagEvery = Integer.parseInt(a[8]); System.out.println("MLCS2 pos=" + pos + " obj=" + obj + " aux_privilegie=" + ax + " regime=" + reg + " monde=" + world + " graine=" + seed + " upd=" + upd + " mode=" + (dev ? "developpement" : tech ? "essai_technique" : "confirmation") + " params=" + m.ps.count() + " diag=" + m.diagEvery + " condition=" + m.xmode);
        int[] ms = m.train(upd, reg, seed, 250, dev && !devFull, null); /* devfull (addendum A4) : développement SANS arrêt anticipé (conservation après retrait de l'aide) */ System.out.println("MAITRISE stable=" + ms[0] + " premiere=" + ms[1] + " secs=" + (System.currentTimeMillis() - t0) / 1000);
        if (dev && m.diagEvery > 0) System.out.print(MlcS2Diag.diag(m, -1)); if (tech) System.out.print(m.grid(40)); else if (!dev) System.out.print(m.grid(200)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
