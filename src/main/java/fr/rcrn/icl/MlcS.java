package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-S (MLC-01 simplifié) : progression diagnostique S0–S5 d'apprentissage contextuel de transformations composées.
 * Monde : 6 couleurs (Z6), mots (primitives, 10), mots-fonctions (6). Chaque épisode affecte AU HASARD une couleur à chaque mot primitif et une transformation affine x → ε·x + b (mod 6) à chaque mot-fonction ;
 * l'étude montre les couleurs des primitives et 2 démonstrations par fonction ; la requête applique une fonction (S2), deux (S3 : f g w = f(g(w))), des combinaisons de types inédites (S4), puis davantage de profondeur/diversité (S5).
 * Types : T (ε = +1, translation) et R (ε = −1, réflexion). Combinaisons (externe, interne) ∈ {TT, TR, RT, RR} ; RT (externe R, interne T) n'apparaît JAMAIS à l'entraînement (S4 = test sur RT).
 * Identifiabilité vérifiée par énumération de toutes les affectations de transformations cohérentes avec les démonstrations (épisodes ambigus rejetés).
 * Tout épisode est tiré avec associations nouvelles : aucune identité de mot n'est apprenable.
 */
public final class MlcS {
    static final int PAD = 0, BOS = 1, SEP = 2, QRY = 3, ANS = 4, EQ = 5, C0 = 6, NC = 6, W0 = 12, NW = 10, F0 = 22, NF = 6, VOC = 28, MAXLEN = 128;
    static final int NSTAGE = 6;
    static int mapApply(int m, int x) { int eps = (m % 2 == 0) ? 1 : -1, b = m / 2; return ((eps * x + b) % NC + NC) % NC; }   // m ∈ 0..11 ; m pair : T, impair : R
    static boolean isR(int m) { return m % 2 == 1; }

    static final class Ep { int[] tok; int[] ans; int nAns; int ansStart; int stage; int aux = -1; boolean rt; int[] funcs; int nFuncs; }

    static Ep gen(Random r, int stage, boolean heldOut) {
        while (true) { Ep e = tryGen(r, stage, heldOut); if (e != null) return e; } }

    static Ep tryGen(Random r, int stage, boolean heldOut) {
        int np = stage == 0 ? 1 : 3 + r.nextInt(stage >= 5 ? 3 : 2);
        List<Integer> ws = new ArrayList<>(); for (int i = 0; i < NW; i++) ws.add(W0 + i); Collections.shuffle(ws, r); int[] pw = new int[np], pc = new int[np]; for (int i = 0; i < np; i++) { pw[i] = ws.get(i); pc[i] = r.nextInt(NC); }
        if (stage >= 2) { Set<Integer> cs = new HashSet<>(); for (int c : pc) cs.add(c); if (cs.size() < 2) return null; }
        int depth = stage <= 1 ? 0 : stage == 2 ? 1 : stage <= 4 ? 2 : 2 + r.nextInt(2);
        int nf = stage <= 1 ? 0 : stage <= 4 ? (stage == 2 ? 1 + r.nextInt(2) : 2 + r.nextInt(2)) : 3 + r.nextInt(3);
        List<Integer> fs = new ArrayList<>(); for (int i = 0; i < NF; i++) fs.add(F0 + i); Collections.shuffle(fs, r); int[] fw = new int[nf], fm = new int[nf]; List<Integer> ms = new ArrayList<>(); for (int i = 0; i < 12; i++) ms.add(i); Collections.shuffle(ms, r);
        for (int i = 0; i < nf; i++) { fw[i] = fs.get(i); fm[i] = ms.get(i); }
        // requête : mot primitif et chaîne de fonctions (externe → interne)
        int qi = r.nextInt(np); int[] chain = new int[depth]; for (int k = 0; k < depth; k++) chain[k] = r.nextInt(nf);
        if (depth >= 2) { boolean ok = true; boolean rt = isR(fm[chain[0]]) && !isR(fm[chain[1]]); if (stage == 4) ok = rt; else ok = !rt; if (stage >= 5) { for (int k = 0; k + 1 < depth; k++) if (isR(fm[chain[k]]) && !isR(fm[chain[k + 1]])) ok = false; } if (!ok) return null; }
        // démonstrations : 2 par fonction utilisée dans la chaîne (entrées = couleurs distinctes de primitives)
        Set<Integer> used = new LinkedHashSet<>(); for (int c : chain) used.add(c); int[][] demo = new int[nf][]; // demo[f] = {w1, w2}
        for (int f : used) { int a = r.nextInt(np), b = r.nextInt(np); if (pc[a] == pc[b]) return null; demo[f] = new int[] { a, b }; }
        // identifiabilité : pour chaque fonction utilisée, énumérer les m cohérents ; réponse unique requise
        int[][] cons = new int[nf][]; for (int f : used) { List<Integer> c = new ArrayList<>(); for (int m = 0; m < 12; m++) if (mapApply(m, pc[demo[f][0]]) == mapApply(fm[f], pc[demo[f][0]]) && mapApply(m, pc[demo[f][1]]) == mapApply(fm[f], pc[demo[f][1]])) c.add(m); cons[f] = c.stream().mapToInt(i -> i).toArray(); }
        int ans = pc[qi]; int aux = -1; for (int k = depth - 1; k >= 0; k--) { ans = mapApply(fm[chain[k]], ans); if (k == depth - 1) aux = ans; }
        if (!uniqueAnswer(pc[qi], chain, cons)) return null;
        // séquence
        List<Integer> t = new ArrayList<>(); t.add(BOS); for (int i = 0; i < np; i++) { t.add(pw[i]); t.add(EQ); t.add(C0 + pc[i]); t.add(SEP); }
        for (int f : used) for (int d = 0; d < 2; d++) { int a = demo[f][d]; t.add(fw[f]); t.add(pw[a]); t.add(EQ); t.add(C0 + mapApply(fm[f], pc[a])); t.add(SEP); }
        t.add(QRY); for (int k = 0; k < depth; k++) t.add(fw[chain[k]]); t.add(pw[qi]); t.add(ANS); int ansStart = t.size();
        int nAns = 1; t.add(C0 + ans);
        // S5 : deux mots interrogés → 2 jetons de réponse (le second mot : même chaîne)
        int[] answers = { C0 + ans };
        if (stage >= 5) { int qj = r.nextInt(np); int a2 = pc[qj]; for (int k = depth - 1; k >= 0; k--) a2 = mapApply(fm[chain[k]], a2); if (!uniqueAnswer(pc[qj], chain, cons)) return null; /* insère le 2e mot avant ANS */ t.clear(); t.add(BOS); for (int i = 0; i < np; i++) { t.add(pw[i]); t.add(EQ); t.add(C0 + pc[i]); t.add(SEP); } for (int f : used) for (int d = 0; d < 2; d++) { int a = demo[f][d]; t.add(fw[f]); t.add(pw[a]); t.add(EQ); t.add(C0 + mapApply(fm[f], pc[a])); t.add(SEP); } t.add(QRY); for (int k = 0; k < depth; k++) t.add(fw[chain[k]]); t.add(pw[qi]); t.add(pw[qj]); t.add(ANS); ansStart = t.size(); t.add(C0 + ans); t.add(C0 + a2); nAns = 2; answers = new int[] { C0 + ans, C0 + a2 }; }
        if (t.size() > MAXLEN) return null;
        Ep e = new Ep(); e.tok = t.stream().mapToInt(i -> i).toArray(); e.ans = answers; e.nAns = nAns; e.ansStart = ansStart; e.stage = stage; e.aux = aux; e.funcs = new int[0]; for (int k = 0; k + 1 < depth; k++) if (isR(fm[chain[k]]) && !isR(fm[chain[k + 1]])) e.rt = true; return e; }

    static boolean uniqueAnswer(int c0, int[] chain, int[][] cons) { Set<Integer> res = new HashSet<>(); enumerate(c0, chain, chain.length - 1, cons, res); return res.size() == 1; }
    static void enumerate(int c, int[] chain, int k, int[][] cons, Set<Integer> res) { if (k < 0) { res.add(c); return; } for (int m : cons[chain[k]]) enumerate(mapApply(m, c), chain, k - 1, cons, res); }

    /** Solveur symbolique INDÉPENDANT : relit uniquement les jetons (pas les affectations) ; énumère les transformations cohérentes. */
    static int[] solve(int[] tok) { Map<Integer, Integer> col = new HashMap<>(); int i = 1; while (i < tok.length && tok[i] >= W0 && tok[i] < W0 + NW) { col.put(tok[i], tok[i + 2] - C0); i += 4; }
        Map<Integer, List<int[]>> demos = new HashMap<>(); while (i < tok.length && tok[i] >= F0 && tok[i] < F0 + NF) { demos.computeIfAbsent(tok[i], z -> new ArrayList<>()).add(new int[] { col.get(tok[i + 1]), tok[i + 3] - C0 }); i += 5; }
        i++; /* QRY */ List<Integer> fchain = new ArrayList<>(); while (tok[i] >= F0 && tok[i] < F0 + NF) { fchain.add(tok[i]); i++; } List<Integer> qw = new ArrayList<>(); while (tok[i] != ANS) { qw.add(tok[i]); i++; }
        int[] out = new int[qw.size()]; for (int q = 0; q < qw.size(); q++) { Set<Integer> res = new HashSet<>(); rec(col.get(qw.get(q)), fchain, fchain.size() - 1, demos, res); if (res.size() != 1) return null; out[q] = C0 + res.iterator().next(); } return out; }
    static void rec(int c, List<Integer> fchain, int k, Map<Integer, List<int[]>> demos, Set<Integer> res) { if (k < 0) { res.add(c); return; } for (int m = 0; m < 12; m++) { boolean ok = true; for (int[] d : demos.get(fchain.get(k))) if (mapApply(m, d[0]) != d[1]) ok = false; if (ok) rec(mapApply(m, c), fchain, k - 1, demos, res); } }

    // ------------------------------------------------------------------ modèle
    static final class Mod { final ParamStore ps = new ParamStore(); final Embedding tok, pos; final AbsNet.CBlk[] blk; final Linear out, aux;
        Mod(long seed) { Random r = new Random(seed * 131 + 11); tok = new Embedding(ps, "tok", VOC, AbsNet.D, r); pos = new Embedding(ps, "pos", MAXLEN, AbsNet.D, r); blk = new AbsNet.CBlk[4]; for (int i = 0; i < 4; i++) blk[i] = new AbsNet.CBlk(ps, "b" + i, 256, r); out = new Linear(ps, "out", AbsNet.D, VOC, r); aux = new Linear(ps, "aux", AbsNet.D, NC, r); }
        Mat hidden(int[] t) { int n = t.length; Mat x = Ops.add(tok.lookup(t), pos.lookup(RelComp2.range(n))); double[][] mk = AbsNet.causal(n); for (AbsNet.CBlk b : blk) x = b.fwd(x, mk); return x; } }
    static Mat loss(Mod m, Ep e, double auxW) { Mat h = m.hidden(e.tok); int[] pos = new int[e.nAns]; for (int k = 0; k < e.nAns; k++) pos[k] = e.ansStart - 1 + k; Mat rows = Ops.gatherRows(h, pos); Mat l = Ops.crossEntropyRows(m.out.forward(rows), e.ans);
        if (auxW > 0 && e.aux >= 0 && e.stage >= 3) { Mat ha = Ops.sliceRows(h, e.ansStart - 1, e.ansStart); l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(m.aux.forward(ha), new int[] { e.aux }), auxW)); } return l; }
    /** (exactitude par jeton, exactitude de la réponse complète) en teacher forcing ; équivalent au décodage glouton : chaque jeton de réponse ne dépend que de ses propres mots de requête. */
    static double[] evalStage(Mod m, int stage, int N, long seed, boolean held) { Random r = new Random(seed); int tokOk = 0, tokN = 0, full = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, stage, held); Tape.reset(); Mat h = m.hidden(e.tok); boolean all = true; for (int k = 0; k < e.nAns; k++) { Mat lg = m.out.forward(Ops.sliceRows(h, e.ansStart - 1 + k, e.ansStart + k)); int b = 0; for (int j = 1; j < VOC; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; tokN++; if (b == e.ans[k]) tokOk++; else all = false; } if (all) full++; } return new double[] { (double) tokOk / tokN, (double) full / N }; }

    // ------------------------------------------------------------------ références
    static String references(int stage, int N, long seed) { Random r = new Random(seed); int chance = 0, copyPrim = 0, lastDemo = 0, maj = 0, oracle = 0, ident = 0; int[] cnt = new int[VOC]; List<Ep> es = new ArrayList<>(); for (int i = 0; i < N; i++) es.add(gen(r, stage, stage == 4));
        for (Ep e : es) for (int a : e.ans) cnt[a]++; int mj = C0; for (int c = C0; c < C0 + NC; c++) if (cnt[c] > cnt[mj]) mj = c;
        for (Ep e : es) { int[] s = solve(e.tok); if (s != null && Arrays.equals(s, e.ans)) oracle++; if (e.ans[0] == mj) maj++; // copie : couleur de la dernière paire d'étude
            int lastPair = -1; for (int i = 0; i < e.tok.length - 2; i++) if (e.tok[i] >= W0 && e.tok[i] < W0 + NW && e.tok[i + 1] == EQ && e.tok[i + 2] >= C0 && e.tok[i + 2] < C0 + NC && i + 3 < e.tok.length && e.tok[i + 3] == SEP && (i == 0 || e.tok[i - 1] == BOS || e.tok[i - 1] == SEP)) lastPair = e.tok[i + 2]; if (lastPair == e.ans[0]) lastDemo++;
            // copie de la couleur du mot interrogé (ignore les fonctions)
            int qa = -1; for (int i = 0; i < e.tok.length; i++) if (e.tok[i] == ANS) { qa = i; break; } int qw = e.tok[qa - (e.nAns == 2 ? 2 : 1)]; int cc = -1; for (int i = 0; i + 2 < e.tok.length; i++) if (e.tok[i] == qw && e.tok[i + 1] == EQ) { cc = e.tok[i + 2]; break; } if (cc == e.ans[0]) copyPrim++; }
        return String.format("REF S%d chance=%.3f majorite=%.3f copie_derniere_paire=%.3f copie_couleur_du_mot=%.3f solveur_enumeratif=%.3f", stage, 1.0 / NC, (double) maj / N, (double) lastDemo / N, (double) copyPrim / N, (double) oracle / N).replace(',', '.'); }

    // ------------------------------------------------------------------ entraînement
    static final class Cfg { String reg = "JOINT"; int updates = 600, batch = 32, maxStage = 5; double aux = 0; int cap = 250; double mastery = 0.95; }
    static int drawStage(Random r, Cfg c, int cur) { while (true) { int s = c.reg.equals("JOINT") ? r.nextInt(c.maxStage + 1) : (r.nextDouble() < 0.7 ? cur : r.nextInt(cur + 1)); if (s != 4) return s; } }  // S4 = combinaisons retenues : JAMAIS à l'entraînement
    static void run(long seed, Cfg c) { Mod m = new Mod(seed); Random r = new Random(seed * 104729L + 9); int cur = 0, inStage = 0; long t0 = System.nanoTime();
        System.out.printf("PARAMS %d reg=%s seed=%d updates=%d batch=%d maxStage=%d aux=%.2f cap=%d%n", m.ps.count(), c.reg, seed, c.updates, c.batch, c.maxStage, c.aux, c.cap);
        for (int st = 0; st < c.updates; st++) { m.ps.zeroGrad(); double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0);
            for (int b = 0; b < c.batch; b++) { int s = drawStage(r, c, cur); Ep e = gen(r, s, false); Tape.reset(); Tape.backward(loss(m, e, c.aux)); }
            m.ps.scaleGrad(1.0 / c.batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr); inStage++;
            if (c.reg.equals("CUR") && (st + 1) % 50 == 0) { double[] a = evalStage(m, cur, 100, 9000 + cur, cur == 4); boolean master = a[1] >= c.mastery; if (master || inStage >= c.cap) { System.out.println(String.format("STAGE_END S%d updates=%d total_updates=%d exact=%.3f %s", cur, inStage, st + 1, a[1], master ? "MAITRISE" : "PLAFOND_ATTEINT").replace(',', '.')); if (cur < c.maxStage) { cur = cur == 3 ? 5 : cur + 1; inStage = 0; } } }
            if ((st + 1) % 100 == 0) System.out.printf("EV upd=%d secs=%.0f stage_courant=%d%n", st + 1, (System.nanoTime() - t0) / 1e9, cur); }
        System.out.printf("FINAL secs=%.0f%n", (System.nanoTime() - t0) / 1e9);
        for (int s = 0; s <= 5; s++) { double[] a = evalStage(m, s, 200, 7000 + s, s == 4); System.out.println(String.format("ACC S%d jeton=%.3f complete=%.3f", s, a[0], a[1]).replace(',', '.')); }
        // profondeur inédite (S5x : profondeur 4, jamais vue) et RT en S5 (combinaisons retenues)
        double[] ax = evalDepth4(m, 200, 7100); System.out.println(String.format("ACC S5x_profondeur4_inedite jeton=%.3f complete=%.3f", ax[0], ax[1]).replace(',', '.')); }
    static double[] evalDepth4(Mod m, int N, long seed) { Random r = new Random(seed); int ok = 0, n = 0, full = 0; while (n < N) { Ep e = tryDepth(r, 4); if (e == null) continue; n++; Tape.reset(); Mat h = m.hidden(e.tok); boolean all = true; for (int k = 0; k < e.nAns; k++) { Mat lg = m.out.forward(Ops.sliceRows(h, e.ansStart - 1 + k, e.ansStart + k)); int b = 0; for (int j = 1; j < VOC; j++) if (lg.get(0, j) > lg.get(0, b)) b = j; if (b == e.ans[k]) ok++; else all = false; } if (all) full++; } return new double[] { (double) ok / (N * 1.0), (double) full / N }; }
    /** profondeur 4 (stade 5 modifié) : simple générateur local réutilisant tryGen via un stage fictif impossible ; construit à la main. */
    static Ep tryDepth(Random r, int depth) { int np = 4; List<Integer> ws = new ArrayList<>(); for (int i = 0; i < NW; i++) ws.add(W0 + i); Collections.shuffle(ws, r); int[] pw = new int[np], pc = new int[np]; for (int i = 0; i < np; i++) { pw[i] = ws.get(i); pc[i] = r.nextInt(NC); } Set<Integer> cs = new HashSet<>(); for (int c : pc) cs.add(c); if (cs.size() < 2) return null;
        int nf = 4; List<Integer> fs = new ArrayList<>(); for (int i = 0; i < NF; i++) fs.add(F0 + i); Collections.shuffle(fs, r); int[] fw = new int[nf], fm = new int[nf]; List<Integer> ms = new ArrayList<>(); for (int i = 0; i < 12; i++) ms.add(i); Collections.shuffle(ms, r); for (int i = 0; i < nf; i++) { fw[i] = fs.get(i); fm[i] = ms.get(i); }
        int[] chain = new int[depth]; for (int k = 0; k < depth; k++) chain[k] = r.nextInt(nf); for (int k = 0; k + 1 < depth; k++) if (isR(fm[chain[k]]) && !isR(fm[chain[k + 1]])) return null; int qi = r.nextInt(np);
        Set<Integer> used = new LinkedHashSet<>(); for (int c : chain) used.add(c); int[][] demo = new int[nf][]; for (int f : used) { int a = r.nextInt(np), b = r.nextInt(np); if (pc[a] == pc[b]) return null; demo[f] = new int[] { a, b }; }
        int[][] cons = new int[nf][]; for (int f : used) { List<Integer> c = new ArrayList<>(); for (int m = 0; m < 12; m++) if (mapApply(m, pc[demo[f][0]]) == mapApply(fm[f], pc[demo[f][0]]) && mapApply(m, pc[demo[f][1]]) == mapApply(fm[f], pc[demo[f][1]])) c.add(m); cons[f] = c.stream().mapToInt(i -> i).toArray(); } if (!uniqueAnswer(pc[qi], chain, cons)) return null;
        int ans = pc[qi]; for (int k = depth - 1; k >= 0; k--) ans = mapApply(fm[chain[k]], ans);
        List<Integer> t = new ArrayList<>(); t.add(BOS); for (int i = 0; i < np; i++) { t.add(pw[i]); t.add(EQ); t.add(C0 + pc[i]); t.add(SEP); } for (int f : used) for (int d = 0; d < 2; d++) { int a = demo[f][d]; t.add(fw[f]); t.add(pw[a]); t.add(EQ); t.add(C0 + mapApply(fm[f], pc[a])); t.add(SEP); }
        t.add(QRY); for (int k = 0; k < depth; k++) t.add(fw[chain[k]]); t.add(pw[qi]); t.add(ANS); Ep e = new Ep(); e.ansStart = t.size(); t.add(C0 + ans); if (t.size() > MAXLEN) return null; e.tok = t.stream().mapToInt(i -> i).toArray(); e.ans = new int[] { C0 + ans }; e.nAns = 1; e.stage = 5; return e; }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { MlcSTest.selftest(); return; }
        long seed = Long.parseLong(a[1]); Cfg c = new Cfg(); c.reg = a[0]; for (int i = 2; i < a.length; i++) { String[] kv = a[i].split("="); switch (kv[0]) { case "updates": c.updates = Integer.parseInt(kv[1]); break; case "aux": c.aux = Double.parseDouble(kv[1]); break; case "cap": c.cap = Integer.parseInt(kv[1]); break; case "maxStage": c.maxStage = Integer.parseInt(kv[1]); break; case "batch": c.batch = Integer.parseInt(kv[1]); break; default: throw new IllegalArgumentException(kv[0]); } }
        run(seed, c); }
}
