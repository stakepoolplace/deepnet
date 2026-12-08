package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — diagnostic MLC-S1 : récupération associative en contexte (format MLC-S : BOS (w = c ;)×np QRY w ANS → c).
 * Modèles : TF (transformeur causal 4 blocs, D=64, comme MlcS) avec options pos=learned|none, bind=1 (FOURNI : l'embedding du mot est ajouté à l'entrée de sa couleur),
 * qry=1 (FOURNI : l'embedding du mot interrogé est ajouté à l'entrée ANS) ; KV (FOURNI : attention clé-valeur explicite sur les paires analysées, plongements appris) ;
 * TPR (FOURNI : mémoire Σ e(w) ⊗ e(c), lecture bilinéaire e(wq)·S, composants de BIND-01).
 * Audits (TF) : sondes linéaires par couche (identité du mot interrogé à ANS ; mot lié à chaque couleur ; couleur correcte à ANS), sélection (poids d'attention ANS → couleur/mot corrects),
 * sensibilité aux distracteurs (np = 1..6), normes de gradient par bloc, surapprentissage d'un petit ensemble, test du masque causal. Référence exacte : solveur (1,000).
 */
public final class MlcS1Diag {
    static final int PAD = 0, BOS = 1, SEP = 2, QRY = 3, ANS = 4, EQ = 5, C0 = 6, NC = 6, W0 = 12, NW = 10, VOC = 28, MAXLEN = 64, D = AbsNet.D;
    static final class Ep { int[] tok, pw, pc; int np, qi, ans, ansPos; }
    static Ep gen(Random r, int np) { Ep e = new Ep(); e.np = np; List<Integer> ws = new ArrayList<>(); for (int i = 0; i < NW; i++) ws.add(W0 + i); Collections.shuffle(ws, r); e.pw = new int[np]; e.pc = new int[np];
        for (int i = 0; i < np; i++) { e.pw[i] = ws.get(i); e.pc[i] = r.nextInt(NC); } e.qi = r.nextInt(np); e.ans = C0 + e.pc[e.qi];
        List<Integer> t = new ArrayList<>(); t.add(BOS); for (int i = 0; i < np; i++) { t.add(e.pw[i]); t.add(EQ); t.add(C0 + e.pc[i]); t.add(SEP); } t.add(QRY); t.add(e.pw[e.qi]); t.add(ANS); e.ansPos = t.size() - 1; e.tok = t.stream().mapToInt(i -> i).toArray(); return e; }
    static int solve(Ep e) { int q = e.tok[e.ansPos - 1]; for (int i = 1; i + 2 < e.ansPos; i += 4) if (e.tok[i] == q) return e.tok[i + 2]; return -1; }

    static final class Opt { String arch = "TF", pos = "learned"; boolean bind, qry; int layers = 4, npMin = 2, npMax = 5, batch = 32; double lr = 1e-3; }

    static final class Mod { final Opt o; final ParamStore ps = new ParamStore(); final Embedding tok, pos; final AbsNet.CBlk[] blk; final Linear out, kq, kk, kv; List<Mat> layerOut = new ArrayList<>(); List<Mat> attn = new ArrayList<>();
        Mod(Opt o, long seed) { this.o = o; Random r = new Random(seed * 131 + 11); tok = new Embedding(ps, "tok", VOC, D, r); pos = new Embedding(ps, "pos", MAXLEN, D, r); blk = new AbsNet.CBlk[o.layers]; for (int i = 0; i < o.layers; i++) blk[i] = new AbsNet.CBlk(ps, "b" + i, 256, r); out = new Linear(ps, "out", D, VOC, r); kq = new Linear(ps, "kq", D, D, r); kk = new Linear(ps, "kk", D, D, r); kv = new Linear(ps, "kv", D, D, r); }
        /** logits de la réponse (1×VOC). */
        Mat answer(Ep e, boolean keep) { switch (o.arch) {
            case "KV": { int np = e.np; int[] w = new int[np], c = new int[np]; for (int i = 0; i < np; i++) { w[i] = e.tok[1 + 4 * i]; c[i] = e.tok[3 + 4 * i]; } Mat K = kk.forward(tok.lookup(w)), V = kv.forward(tok.lookup(c)), q = kq.forward(tok.lookup(e.tok[e.ansPos - 1]));
                Mat a = Ops.softmaxRows(Ops.scale(Ops.matmul(q, Ops.transpose(K)), 1.0 / Math.sqrt(D))); return out.forward(Ops.matmul(a, V)); }
            case "TPR": { int np = e.np; int[] w = new int[np], c = new int[np]; for (int i = 0; i < np; i++) { w[i] = e.tok[1 + 4 * i]; c[i] = e.tok[3 + 4 * i]; } Mat S = Ops.matmul(Ops.transpose(kk.forward(tok.lookup(w))), kv.forward(tok.lookup(c))); return out.forward(Ops.matmul(kq.forward(tok.lookup(e.tok[e.ansPos - 1])), S)); }
            default: { Mat h = hidden(e, keep); return out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)); } } }
        Mat hidden(Ep e, boolean keep) { int n = e.tok.length; Mat x = tok.lookup(e.tok); if (o.pos.equals("learned")) x = Ops.add(x, pos.lookup(RelComp2.range(n)));
            if (o.bind || o.qry) { double[][] sel = new double[n][VOC]; boolean any = false; for (int i = 0; i < n; i++) { if (o.bind && i >= 3 && e.tok[i] >= C0 && e.tok[i] < C0 + NC && e.tok[i - 1] == EQ) { sel[i][e.tok[i - 2]] = 1; any = true; } if (o.qry && i == e.ansPos) { sel[i][e.tok[i - 1]] = 1; any = true; } } if (any) x = Ops.add(x, Ops.matmul(Ops.constant(sel), tok.E)); }
            double[][] mk = AbsNet.causal(n); if (keep) { layerOut.clear(); attn.clear(); }
            for (AbsNet.CBlk b : blk) { Mat hh = b.l1.forward(x); ContextualAttention.Result ar = b.at.forward(hh, hh, null, null, null, null, mk); x = Ops.add(x, ar.out); x = Ops.add(x, b.ff.forward(b.l2.forward(x))); if (keep) { layerOut.add(x); attn.add(ar.weights); } }
            return x; } }

    static void train(Mod m, int updates, Random r, List<Ep> fixed) { for (int st = 0; st < updates; st++) { m.ps.zeroGrad(); for (int b = 0; b < m.o.batch; b++) { Ep e = fixed != null ? fixed.get((st * m.o.batch + b) % fixed.size()) : gen(r, m.o.npMin + r.nextInt(m.o.npMax - m.o.npMin + 1)); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.answer(e, false), new int[] { e.ans })); }
            m.ps.scaleGrad(1.0 / m.o.batch); m.ps.clipGlobalNorm(1.0); m.ps.adamStep(m.o.lr * Math.min(1.0, (st + 1) / 100.0)); } }
    static int argmax(Mat m, int row) { int b = 0; for (int j = 1; j < m.c; j++) if (m.get(row, j) > m.get(row, b)) b = j; return b; }
    static double acc(Mod m, int np, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, np); Tape.reset(); if (argmax(m.answer(e, false), 0) == e.ans) ok++; } return (double) ok / N; }
    /** références sans liaison : couleur présente au hasard, dernière couleur, première couleur. */
    static double[] refs(int np, int N, long seed) { Random r = new Random(seed); int rnd = 0, last = 0, first = 0, ex = 0; for (int i = 0; i < N; i++) { Ep e = gen(r, np); if (C0 + e.pc[r.nextInt(np)] == e.ans) rnd++; if (C0 + e.pc[np - 1] == e.ans) last++; if (C0 + e.pc[0] == e.ans) first++; if (solve(e) == e.ans) ex++; } return new double[] { (double) rnd / N, (double) last / N, (double) first / N, (double) ex / N }; }

    /** sonde linéaire a posteriori : X (features), y ; 70 % entraînement / 30 % test. */
    static double probe(List<double[]> X, List<Integer> y, int ncls, long seed) { int n = X.size(), ntr = n * 7 / 10; ParamStore ps = new ParamStore(); Linear p = new Linear(ps, "p", X.get(0).length, ncls, new Random(seed)); double[][] xa = X.subList(0, ntr).toArray(new double[0][]); int[] ya = y.subList(0, ntr).stream().mapToInt(Integer::intValue).toArray();
        for (int it = 0; it < 300; it++) { ps.zeroGrad(); Tape.reset(); Tape.backward(Ops.crossEntropyRows(p.forward(Ops.constant(xa)), ya)); ps.clipGlobalNorm(5); ps.adamStep(1e-2); }
        Tape.reset(); Mat lg = p.forward(Ops.constant(X.subList(ntr, n).toArray(new double[0][]))); int ok = 0; for (int i = 0; i < n - ntr; i++) if (argmax(lg, i) == y.get(ntr + i)) ok++; return (double) ok / (n - ntr); }
    static double[] row(Mat m, int i) { double[] v = new double[m.c]; for (int j = 0; j < m.c; j++) v[j] = m.get(i, j); return v; }

    static void audit(Mod m, long seed) { int L = m.o.layers; List<List<double[]>> qX = new ArrayList<>(), bX = new ArrayList<>(), cX = new ArrayList<>(); List<Integer> qY = new ArrayList<>(), bY = new ArrayList<>(), cY = new ArrayList<>(); for (int l = 0; l < L; l++) { qX.add(new ArrayList<>()); bX.add(new ArrayList<>()); cX.add(new ArrayList<>()); }
        double[] selC = new double[L], selW = new double[L], selO = new double[L]; Random r = new Random(seed); int N = 600;
        for (int i = 0; i < N; i++) { Ep e = gen(r, 4); Tape.reset(); m.hidden(e, true); qY.add(e.tok[e.ansPos - 1] - W0); cY.add(e.ans - C0); int k = r.nextInt(e.np); bY.add(e.pw[k] - W0); int cpos = 3 + 4 * k;
            for (int l = 0; l < L; l++) { Mat h = m.layerOut.get(l); qX.get(l).add(row(h, e.ansPos)); cX.get(l).add(row(h, e.ansPos)); bX.get(l).add(row(h, cpos)); Mat A = m.attn.get(l); int qc = 3 + 4 * e.qi, qw = 1 + 4 * e.qi; selC[l] += A.get(e.ansPos, qc); selW[l] += A.get(e.ansPos, qw); double o = 0; for (int j = 0; j < e.np; j++) if (j != e.qi) o += A.get(e.ansPos, 3 + 4 * j); selO[l] += o / (e.np - 1); } }
        for (int l = 0; l < L; l++) System.out.println(String.format(Locale.US, "AUDIT couche=%d sonde_mot_interroge@ANS=%.3f sonde_mot_lie@couleur=%.3f sonde_couleur_correcte@ANS=%.3f attention_ANS->couleur_correcte=%.3f ->mot_correct=%.3f ->autres_couleurs(moy)=%.3f", l, probe(qX.get(l), qY, NW, 1), probe(bX.get(l), bY, NW, 2), probe(cX.get(l), cY, NC, 3), selC[l] / N, selW[l] / N, selO[l] / N)); }
    static void gradNorms(Mod m, long seed) { Random r = new Random(seed); m.ps.zeroGrad(); for (int b = 0; b < 32; b++) { Ep e = gen(r, 4); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.answer(e, false), new int[] { e.ans })); } StringBuilder sb = new StringBuilder("GRAD_NORMES");
        Map<String, Double> g = new LinkedHashMap<>(); for (Param p : m.ps.all()) { String k = p.name.split("\\.")[0]; double s = 0; for (double x : p.g) s += x * x; g.merge(k, s, Double::sum); } for (Map.Entry<String, Double> en : g.entrySet()) sb.append(" ").append(en.getKey()).append("=").append(String.format(Locale.US, "%.2e", Math.sqrt(en.getValue()) / 32)); System.out.println(sb); }

    public static void main(String[] a) { String mode = a[0]; long seed = Long.parseLong(a[1]); int upd = Integer.parseInt(a[2]); Opt o = new Opt(); for (int i = 3; i < a.length; i++) { String[] kv = a[i].split("="); switch (kv[0]) { case "arch": o.arch = kv[1]; break; case "pos": o.pos = kv[1]; break; case "bind": o.bind = kv[1].equals("1"); break; case "qry": o.qry = kv[1].equals("1"); break; case "layers": o.layers = Integer.parseInt(kv[1]); break; case "np": { String[] q = kv[1].split("-"); o.npMin = Integer.parseInt(q[0]); o.npMax = Integer.parseInt(q[q.length - 1]); break; } case "lr": o.lr = Double.parseDouble(kv[1]); break; default: throw new IllegalArgumentException(kv[0]); } }
        long t0 = System.currentTimeMillis(); Mod m = new Mod(o, seed); System.out.println("MLCS1DIAG mode=" + mode + " arch=" + o.arch + " pos=" + o.pos + " bind=" + o.bind + " qry=" + o.qry + " layers=" + o.layers + " np=" + o.npMin + "-" + o.npMax + " upd=" + upd + " seed=" + seed);
        if (mode.equals("refs")) { for (int np = 1; np <= 6; np++) { double[] rf = refs(np, 4000, 5 + np); System.out.println(String.format(Locale.US, "REF np=%d couleur_presente_hasard=%.3f derniere=%.3f premiere=%.3f solveur_exact=%.3f", np, rf[0], rf[1], rf[2], rf[3])); }
            // masque causal : modifier un jeton après ANS ne change pas l'état à ANS (on ajoute un jeton)
            Mod mm = new Mod(o, seed); Ep e = gen(new Random(3), 4); Tape.reset(); Mat h1 = mm.hidden(e, false); Ep f = new Ep(); f.tok = Arrays.copyOf(e.tok, e.tok.length + 1); f.tok[f.tok.length - 1] = C0 + 3; f.ansPos = e.ansPos; f.np = e.np; Tape.reset(); Mat h2 = mm.hidden(f, false); double d = 0; for (int j = 0; j < D; j++) d = Math.max(d, Math.abs(h1.get(e.ansPos, j) - h2.get(e.ansPos, j))); System.out.println("MASQUE_CAUSAL ecart_max_ANS=" + d); return; }
        if (mode.equals("overfit")) { Random r = new Random(seed); List<Ep> set = new ArrayList<>(); for (int i = 0; i < 32; i++) set.add(gen(r, 4)); train(m, upd, r, set); int ok = 0; for (Ep e : set) { Tape.reset(); if (argmax(m.answer(e, false), 0) == e.ans) ok++; } System.out.println("SURAPPRENTISSAGE 32 episodes np=4 : " + ok + "/32 apres " + upd + " maj"); return; }
        Random r = new Random(seed * 104729L + 9); gradNorms(m, 77); int step = Math.max(1, upd / 4);
        for (int done = 0; done < upd; done += step) { train(m, Math.min(step, upd - done), r, null); StringBuilder sb = new StringBuilder("ACC upd=" + Math.min(upd, done + step)); for (int np = 1; np <= 6; np++) sb.append(" np").append(np).append("=").append(String.format(Locale.US, "%.3f", acc(m, np, 300, 100 + np))); System.out.println(sb + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
        gradNorms(m, 78); if (o.arch.equals("TF")) audit(m, 99); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
