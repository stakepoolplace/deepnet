package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/** V21 — ABS-01 : entraînement et diagnostics (CLI : Abs01 selftest | audit [lexSeed] | &lt;cond&gt; &lt;graine&gt; &lt;total&gt; [k=v ...]). */
public final class Abs01 {
    static int argmax(Mat l) { int b = 0; for (int v = 1; v < l.c; v++) if (l.get(0, v) > l.get(0, b)) b = v; return b; }
    static int pred(AbsNet m, AbsWorld.Ex e) { Tape.reset(); return argmax(m.fwd(e, new Random(7), -1, null, null).ans); }

    static AbsNet configure(String cond, long seed, Map<String, String> o) {
        int levels = Integer.parseInt(o.getOrDefault("levels", "1")); AbsNet m = AbsNet.make(cond, levels, seed);
        if (o.containsKey("l1")) m.wL1 = Double.parseDouble(o.get("l1")); if (o.containsKey("rec")) m.wRec = Double.parseDouble(o.get("rec")); if (o.containsKey("cons")) m.wCons = Double.parseDouble(o.get("cons"));
        if (o.containsKey("l0")) m.wL0 = Double.parseDouble(o.get("l0")); if (o.containsKey("ans")) m.wAns = Double.parseDouble(o.get("ans"));
        if (o.containsKey("tgt")) m.tgt = AbsNet.Tgt.valueOf(o.get("tgt").toUpperCase()); if (o.containsKey("w")) m.fixedW = Integer.parseInt(o.get("w")); return m; }

    static void run(String cond, long seed, int total, Map<String, String> o) throws IOException {
        AbsNet m = configure(cond, seed, o); AbsWorld w = new AbsWorld(Long.parseLong(o.getOrDefault("lex", "17"))); boolean prog = o.getOrDefault("sched", "joint").equals("prog"); boolean kcur = o.getOrDefault("kcur", "0").equals("1"); boolean cur4 = o.getOrDefault("cur4", "0").equals("1"); int kminO = Integer.parseInt(o.getOrDefault("kmin", "2")), kmaxO = Integer.parseInt(o.getOrDefault("kmax", "5"));
        if (m.wL1 > 0 && m.tgt == AbsNet.Tgt.EMA && !m.flat) m.initEma(); Random r = new Random(seed * 104729L + 5); String org = o.getOrDefault("org", "D4"); List<AbsWorld.Ex> stream = null; if (!org.equals("D4")) { List<AbsWorld.Unit> pool = new ArrayList<>(); Random pr = new Random(seed * 31 + 1); for (int i = 0; i < total / 3; i++) pool.add(w.unit(pr, 2, 5)); stream = AbsWorld.organize(pool, org, new Random(seed * 17 + 2)); } int batch = 32, steps = total / batch, ck = Math.max(1, steps / 6); long t0 = System.nanoTime(); double[] comp = new double[6]; int cn = 0;
        System.out.printf("ORG=%s%n", org); System.out.printf("PARAMS %d cond=%s seed=%d total=%d wL0=%.2f wAns=%.2f wL1=%.2f wRec=%.2f wCons=%.2f tgt=%s td=%b levels=%d sched=%s kcur=%b lex=%s%n", m.params(), cond, seed, total, m.wL0, m.wAns, m.wL1, m.wRec, m.wCons, m.tgt, m.td, m.levels, prog ? "prog" : "joint", kcur, o.getOrDefault("lex", "17"));
        for (int st = 0; st < steps; st++) { double lr = 1e-3 * Math.min(1.0, (st + 1) / 100.0); double fr = (double) st / steps; double kAns = prog && fr < 0.3 ? 0 : 1, kCons = prog && fr < 0.3 ? 0 : 1; int kmax = cur4 ? (fr < 0.25 ? 2 : fr < 0.5 ? 3 : fr < 0.75 ? 4 : 5) : kcur ? (fr < 0.34 ? 3 : fr < 0.67 ? 4 : 5) : kmaxO; int kmin = cur4 ? 1 : kminO;
            m.ps.zeroGrad(); for (int b = 0; b < batch; b++) { AbsWorld.Ex e = stream != null ? stream.get((st * batch + b) % stream.size()) : w.gen(r, 0, kmin, kmax); Tape.reset(); Mat l = m.loss(e, r, comp, kAns, kCons); Tape.backward(l); } cn += batch;
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(lr); m.emaStep();
            if ((st + 1) % ck == 0) { System.out.printf("EV ex=%d secs=%.0f L0=%.3f ANS=%.3f L1=%.3f REC=%.3f CONS=%.3f J=%.2f IID=%.3f%n", (st + 1) * batch, (System.nanoTime() - t0) / 1e9, comp[0] / cn, comp[1] / cn, comp[2] / cn, comp[3] / cn, comp[4] / cn, comp[5] / cn, acc(m, w, 0, 200, 5000 + st)); comp = new double[6]; cn = 0; } }
        System.out.printf("FINAL cond=%s params=%d secs=%.0f%n", cond, m.params(), (System.nanoTime() - t0) / 1e9); diagnostics(m, w, seed); }

    static double acc(AbsNet m, AbsWorld w, int mode, int n, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < n; i++) { AbsWorld.Ex e = w.gen(r, mode); if (pred(m, e) == e.answer) ok++; } return (double) ok / n; }

    static void diagnostics(AbsNet m, AbsWorld w, long seed) {
        int N = 600; System.out.printf("ACC IID=%.3f COMP=%.3f LONG=%.3f LOOK=%.3f%n", acc(m, w, 0, N, 11), acc(m, w, 1, N, 12), acc(m, w, 2, N, 13), acc(m, w, 3, N, 14));
        { StringBuilder kb = new StringBuilder("ACC_PAR_K"); for (int k = 1; k <= 5; k++) { Random q = new Random(40 + k); int ok = 0; for (int i = 0; i < 200; i++) { AbsWorld.Ex e = w.gen(q, 0, k, k); if (pred(m, e) == e.answer) ok++; } kb.append(String.format(" K%d=%.3f", k, ok / 200.0)); } System.out.println(kb.toString().replace(',', '.')); }
        // lettre suivante (niveau 0) sur les positions de contenu
        { Random r = new Random(15); int ok = 0, tot = 0, okFirst = 0, nFirst = 0; double nll = 0; for (int i = 0; i < 300; i++) { AbsWorld.Ex e = w.gen(r, 0); Tape.reset(); AbsNet.R rr = m.fwd(e, new Random(7), -1, null, null); int[] tg = AbsNet.nextTargets(e);
                for (int t = 1; t < tg.length; t++) { int b = 0; for (int v = 1; v < rr.l0.c; v++) if (rr.l0.get(t, v) > rr.l0.get(t, b)) b = v; boolean first = e.end[t]; if (b == tg[t]) { ok++; if (first) okFirst++; } tot++; if (first) nFirst++; } }
            System.out.printf("L0_ACC_LETTRE_SUIVANTE=%.3f dont_premiere_lettre_de_motif=%.3f%n", (double) ok / tot, (double) okFirst / Math.max(1, nFirst)); }
        // variantes équivalentes, substitution de motif, permutation de deux motifs adjacents (niveau entrée)
        { Random r = new Random(16); int same = 0, okRe = 0, n1 = 300; for (int i = 0; i < n1; i++) { AbsWorld.Ex e = w.gen(r, 0), f = w.reVariant(e, r); int p = pred(m, e), q = pred(m, f); if (p == q) same++; if (q == f.answer) okRe++; }
            System.out.printf("VARIANTES_EQUIVALENTES meme_prediction=%.3f exactitude=%.3f%n", (double) same / n1, (double) okRe / n1);
            int str = 0, fol = 0, ine = 0, nn = 0; for (int i = 0; i < 600 && nn < 300; i++) { AbsWorld.Ex e = w.gen(r, 0); int k = r.nextInt(e.K), mm = r.nextInt(AbsWorld.NM); AbsWorld.Ex f = w.replace(e, k, mm, r); if (f.answer == e.answer) continue; nn++; int p = pred(m, f); str++; if (p == f.answer) fol++; else if (p == e.answer) ine++; }
            System.out.printf("SUBSTITUTION_MOTIF strict=%d suit_nouvelle_reponse=%.3f inertie=%.3f%n", str, (double) fol / Math.max(1, str), (double) ine / Math.max(1, str));
            int ps = 0, pf = 0, pi = 0; nn = 0; for (int i = 0; i < 900 && nn < 300; i++) { AbsWorld.Ex e = w.gen(r, 0); int k = r.nextInt(e.K - 1); int[] ms = e.motifs.clone(); int t = ms[k]; ms[k] = ms[k + 1]; ms[k + 1] = t; AbsWorld.Ex f = w.render(e.type, ms, new int[e.K]); if (f.answer == e.answer) continue; nn++; int p = pred(m, f); ps++; if (p == f.answer) pf++; else if (p == e.answer) pi++; }
            System.out.printf("PERMUTATION_ADJACENTE strict=%d suit_nouvelle_reponse=%.3f inertie=%.3f%n", ps, (double) pf / Math.max(1, ps), (double) pi / Math.max(1, ps)); }
        if (m.flat) return;
        // frontières, effondrement, identité des concepts
        Random r = new Random(17); int tp = 0, fp = 0, fn = 0, ex = 0, nSeg = 0; List<double[]> Es = new ArrayList<>(); List<Integer> mot = new ArrayList<>(), var = new ArrayList<>(); double[][] sums = null; double jsum = 0; int top1 = 0, topN = 0; double chance = 0;
        for (int i = 0; i < 300; i++) { AbsWorld.Ex e = w.gen(r, 0); Tape.reset(); AbsNet.R rr = m.fwd(e, new Random(7), -1, null, null); AbsNet.HLevel.Out o = rr.outs.get(0); int mlen = o.ends.length; jsum += o.J;
            for (int t = 0; t < mlen; t++) { boolean tr = e.end[t + 2]; if (o.ends[t] && tr) tp++; else if (o.ends[t]) fp++; else if (tr) fn++; }
            int s = 0; for (int j = 0; j < o.J; j++) { int en = -1, st = s; for (int t = 0; t < mlen; t++) if (o.slot[t] == j) { en = t; } // fin du segment j
                // segment exactement égal à un motif vrai : mêmes bornes
                int trueIdx = -1; for (int k = 0; k < e.K; k++) { int tEnd = e.segEnd[k] - 2, tStart = k == 0 ? 0 : e.segEnd[k - 1] - 1; int mStart = -1; for (int t = 0; t < mlen; t++) if (o.slot[t] == j) { mStart = t; break; } if (tEnd == en && tStart == mStart) trueIdx = k; }
                if (trueIdx >= 0) { Es.add(o.E.copyOfRow(j)); mot.add(e.motifs[trueIdx]); var.add(e.variantCode[trueIdx]); ex++; } nSeg++; }
            if (o.J >= 2) { Mat q = AbsNet.lnc(Ops.sliceRows(o.Pred, 0, o.J - 1)), tn = AbsNet.lnc(o.E); for (int j = 0; j < o.J - 1; j++) { int b = -1; double bv = -1e18; for (int k = 0; k < o.J; k++) { double sc = 0; for (int c = 0; c < AbsNet.D; c++) sc += q.get(j, c) * tn.get(k, c); if (sc > bv) { bv = sc; b = k; } } topN++; if (b == j + 1) top1++; chance += 1.0 / o.J; } } }
        System.out.printf("FRONTIERES precision=%.3f rappel=%.3f segments_moy=%.2f segments_alignes_sur_motif=%.3f%n", tp / (double) Math.max(1, tp + fp), tp / (double) Math.max(1, tp + fn), jsum / 300, ex / (double) Math.max(1, nSeg));
        System.out.printf("PREDICTION_CONCEPT top1_dans_sequence=%.3f hasard=%.3f%n", top1 / (double) Math.max(1, topN), chance / Math.max(1, topN));
        if (Es.size() > 50) { int n = Es.size(); double[] mean = new double[AbsNet.D]; for (double[] v : Es) for (int c = 0; c < AbsNet.D; c++) mean[c] += v[c] / n; double tr = 0, fr = 0; double[][] cov = new double[AbsNet.D][AbsNet.D]; for (double[] v : Es) for (int a = 0; a < AbsNet.D; a++) for (int b = 0; b < AbsNet.D; b++) cov[a][b] += (v[a] - mean[a]) * (v[b] - mean[b]) / n; for (int a = 0; a < AbsNet.D; a++) { tr += cov[a][a]; for (int b = 0; b < AbsNet.D; b++) fr += cov[a][b] * cov[a][b]; }
            double sd = 0; for (int a = 0; a < AbsNet.D; a++) sd += Math.sqrt(cov[a][a]) / AbsNet.D; System.out.printf("EFFONDREMENT ecart_type_moyen=%.4f rang_effectif_PR=%.2f (borne %d) n=%d%n", sd, tr * tr / Math.max(fr, 1e-12), AbsNet.D, n);
            // identité : centroïde par motif sur la moitié paire, test sur l'impaire ; stabilité (même motif, variantes) et sensibilité (motifs différents)
            double[][] cen = new double[AbsWorld.NM][AbsNet.D]; int[] cc = new int[AbsWorld.NM]; for (int i = 0; i < n; i += 2) { cc[mot.get(i)]++; for (int c = 0; c < AbsNet.D; c++) cen[mot.get(i)][c] += Es.get(i)[c]; } for (int k = 0; k < AbsWorld.NM; k++) if (cc[k] > 0) for (int c = 0; c < AbsNet.D; c++) cen[k][c] /= cc[k];
            int ok = 0, nt = 0; for (int i = 1; i < n; i += 2) { int b = -1; double bv = 1e18; for (int k = 0; k < AbsWorld.NM; k++) { if (cc[k] == 0) continue; double d = 0; for (int c = 0; c < AbsNet.D; c++) { double x = Es.get(i)[c] - cen[k][c]; d += x * x; } if (d < bv) { bv = d; b = k; } } nt++; if (b == mot.get(i)) ok++; }
            double sameV = 0, diffV = 0, diffM = 0; int ns = 0, nd = 0, nm = 0; Random q = new Random(3); for (int t = 0; t < 4000; t++) { int a = q.nextInt(n), b = q.nextInt(n); if (a == b) continue; double cs = cos(Es.get(a), Es.get(b)); if (mot.get(a).equals(mot.get(b))) { if (var.get(a).equals(var.get(b))) { sameV += cs; ns++; } else { diffV += cs; nd++; } } else { diffM += cs; nm++; } }
            System.out.printf("CONCEPT_IDENTITE_motif_par_centroide=%.3f (hasard %.3f) cos_meme_variante=%.3f cos_variante_equivalente=%.3f cos_motifs_differents=%.3f%n", ok / (double) Math.max(1, nt), 1.0 / AbsWorld.NM, sameV / Math.max(1, ns), diffV / Math.max(1, nd), diffM / Math.max(1, nm)); }
        // transplantation et neutralisation au niveau du vecteur conceptuel (premier segment aligné de k = 1)
        { Random q = new Random(18); int sameN = 0, sameKeep = 0, difN = 0, difFol = 0, difIn = 0, abN = 0, abChg = 0; for (int i = 0; i < 600 && (sameN < 150 || difN < 150); i++) { AbsWorld.Ex a = w.gen(q, 0), b = w.gen(q, 0); int k = q.nextInt(a.K); int kb = q.nextInt(b.K); int segJ = alignedSlot(m, a, k); int segB = alignedSlot(m, b, kb); if (segJ < 0 || segB < 0) continue;
                Tape.reset(); AbsNet.R rb = m.fwd(b, new Random(7), -1, null, null); Mat don = Ops.sliceRows(rb.outs.get(0).E, segB, segB + 1).detach(); int base = pred(m, a); Tape.reset(); int pt = argmax(m.fwd(a, new Random(7), segJ, don, null).ans);
                if (a.motifs[k] == b.motifs[kb]) { sameN++; if (pt == base) sameKeep++; } else { AbsWorld.Ex h = w.replace(a, k, b.motifs[kb], q); if (h.answer != a.answer) { difN++; if (pt == h.answer) difFol++; else if (pt == a.answer) difIn++; } }
                if (abN < 150) { abN++; Tape.reset(); int pa = argmax(m.fwd(a, new Random(7), segJ, Ops.constant(new double[][] { filled0() }), null).ans); if (pa != base) abChg++; } }
            System.out.printf("TRANSPLANT_CONCEPT meme_motif_inchange=%.3f (n=%d) autre_motif strict=%d suit_donneur=%.3f inertie=%.3f ; NEUTRALISATION_vecteur_nul prediction_modifiee=%.3f (n=%d)%n", sameKeep / (double) Math.max(1, sameN), sameN, difN, difFol / (double) Math.max(1, difN), difIn / (double) Math.max(1, difN), abChg / (double) Math.max(1, abN), abN); } }
    static double[] filled0() { return new double[AbsNet.D]; }
    static double cos(double[] a, double[] b) { double s = 0, x = 0, y = 0; for (int i = 0; i < a.length; i++) { s += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return s / Math.sqrt(x * y + 1e-12); }
    /** indice du segment du modèle qui coïncide exactement avec le motif k vrai, ou -1. */
    static int alignedSlot(AbsNet m, AbsWorld.Ex e, int k) { Tape.reset(); AbsNet.HLevel.Out o = m.fwd(e, new Random(7), -1, null, null).outs.get(0); int tEnd = e.segEnd[k] - 2, tStart = k == 0 ? 0 : e.segEnd[k - 1] - 1; int j = o.slot[tEnd]; for (int t = 0; t < o.slot.length; t++) if ((o.slot[t] == j) != (t >= tStart && t <= tEnd)) return -1; return j; }

    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { Abs01Test.selftest(); return; }
        if (a[0].equals("audit")) { System.out.println(new AbsWorld(a.length > 1 ? Long.parseLong(a[1]) : 17).audit(60000)); return; }
        Map<String, String> o = new HashMap<>(); for (int i = 3; i < a.length; i++) { String[] kv = a[i].split("=", 2); o.put(kv[0], kv[1]); } run(a[0], Long.parseLong(a[1]), Integer.parseInt(a[2]), o); }
}
