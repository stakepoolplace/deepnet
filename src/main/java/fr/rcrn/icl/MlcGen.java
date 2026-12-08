package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — diagnostic de GÉNÉRALISATION associative (directive §9 ; préparation, PROTOCOL_V21_MLCGEN.md). Instrument MLC-S1 (mêmes jetons, même tâche) ; modèle identique à
 * MlcS1Rep.Mod (4 blocs, D = 64) avec trois modes de position : ABS (plongement absolu appris, comme MlcS1Rep), OFF (absolu + décalage aléatoire de départ à l'entraînement :
 * toutes les positions 0–95 sont entraînées), NOPE (aucun plongement de position ; l'attention causale seule fournit l'ordre).
 * Objectif : celui de G1/M3 (décalages manuels) pour obtenir rapidement des circuits maîtrisés ; l'objet du diagnostic est la GÉNÉRALISATION, non la vitesse.
 * Facteurs d'évaluation (séparés) : nombre de paires np (1–8), distracteurs (SEP insérés après chaque paire), distance clé–requête (SEP avant QRY), décalage de position de départ,
 * longueur totale. Entraînement : np 2–5, sans distracteurs ni remplissage (base) ou à longueurs variables (VAR : distracteurs 0–2 et remplissage 0–6), longueurs d'évaluation
 * tenues à part (np 6–8 jamais vus).
 */
public final class MlcGen {
    static final int D = AbsNet.D, MAXPOS = 96, VOC = MlcS1Rep.VOC;
    static final class Ep { int[] tok; int ans, ansPos, np, offset; }
    static Ep build(Random r, int np, int distract, int filler, int offset) { List<Integer> ws = new ArrayList<>(); for (int i = 0; i < MlcS1Rep.NW; i++) ws.add(MlcS1Rep.W0 + i); Collections.shuffle(ws, r); int[] pw = new int[np], pc = new int[np]; for (int i = 0; i < np; i++) { pw[i] = ws.get(i); pc[i] = r.nextInt(MlcS1Rep.NC); } int qi = r.nextInt(np);
        List<Integer> t = new ArrayList<>(); t.add(MlcS1Rep.BOS); for (int i = 0; i < np; i++) { t.add(pw[i]); t.add(MlcS1Rep.EQ); t.add(MlcS1Rep.C0 + pc[i]); t.add(MlcS1Rep.SEP); for (int d = 0; d < distract; d++) t.add(MlcS1Rep.SEP); }
        for (int f = 0; f < filler; f++) t.add(MlcS1Rep.SEP); t.add(MlcS1Rep.QRY); t.add(pw[qi]); t.add(MlcS1Rep.ANS); Ep e = new Ep(); e.tok = t.stream().mapToInt(i -> i).toArray(); e.ansPos = e.tok.length - 1; e.ans = MlcS1Rep.C0 + pc[qi]; e.np = np; e.offset = offset; return e; }

    final String pos; final ParamStore ps = new ParamStore(); final Embedding tok, pe; final AbsNet.CBlk[] blk; final Linear out, aux;
    MlcGen(String pos, long seed) { this.pos = pos; Random r = new Random(seed * 131 + 11); tok = new Embedding(ps, "tok", VOC, D, r); pe = new Embedding(ps, "pos", MAXPOS, D, r); blk = new AbsNet.CBlk[4]; for (int i = 0; i < 4; i++) blk[i] = new AbsNet.CBlk(ps, "b" + i, 256, r); out = new Linear(ps, "out", D, VOC, r); aux = new Linear(ps, "aux", D, VOC, r); }
    Mat hidden(Ep e) { int n = e.tok.length; Mat x = tok.lookup(e.tok); if (!pos.equals("NOPE")) { int[] p = new int[n]; for (int i = 0; i < n; i++) p[i] = Math.min(MAXPOS - 1, e.offset + i); x = Ops.add(x, pe.lookup(p)); } double[][] mk = AbsNet.causal(n); for (AbsNet.CBlk b : blk) x = b.fwd(x, mk); return x; }
    Mat loss(Ep e) { Mat h = hidden(e); Mat l = Ops.crossEntropyRows(out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), new int[] { e.ans });
        List<Integer> eqP = new ArrayList<>(), eqT = new ArrayList<>(), p = new ArrayList<>(), t = new ArrayList<>(); for (int i = 0; i + 1 < e.ansPos; i++) if (e.tok[i] == MlcS1Rep.EQ) { eqP.add(i); eqT.add(e.tok[i + 1]); p.add(i + 1); t.add(e.tok[i - 1]); } p.add(e.ansPos); t.add(e.tok[e.ansPos - 1]);
        l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(out.forward(Ops.gatherRows(h, ia(eqP))), ia(eqT)), MlcS1Rep.W_OBS));
        return Ops.add(l, Ops.scale(Ops.crossEntropyRows(aux.forward(Ops.gatherRows(h, ia(p))), ia(t)), MlcS1Rep.W_AUX)); }
    static int[] ia(List<Integer> l) { return l.stream().mapToInt(i -> i).toArray(); }
    int predict(Ep e) { Tape.reset(); return MlcS1Rep.argmax(out.forward(Ops.sliceRows(hidden(e), e.ansPos, e.ansPos + 1)), 0); }
    /** régime d'entraînement : BASE (np 2–5, sans distracteurs, décalage 0) ; VAR (distracteurs 0–2, remplissage 0–6) ; OFF ajoute un décalage aléatoire 0–(MAXPOS − longueur). */
    Ep trainEp(Random r, String regime) { int np = 2 + r.nextInt(4); int d = regime.contains("VAR") ? r.nextInt(3) : 0, f = regime.contains("VAR") ? r.nextInt(7) : 0; Ep e = build(r, np, d, f, 0); if (pos.equals("OFF")) e.offset = r.nextInt(Math.max(1, MAXPOS - e.tok.length)); return e; }
    int train(String regime, int upd, long seed, int every) { Random r = new Random(seed * 104729L + 9); int mastered = -1; for (int st = 0; st < upd; st++) { ps.zeroGrad(); for (int b = 0; b < 32; b++) { Tape.reset(); Tape.backward(loss(trainEp(r, regime))); } ps.scaleGrad(1.0 / 32); ps.clipGlobalNorm(1.0); ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0));
            if ((st + 1) % every == 0 && mastered < 0) { boolean ok = true; for (int np = 3; np <= 5; np++) if (acc(np, 0, 0, 0, 200, 100 + np) < 0.95) ok = false; if (ok) mastered = st + 1; } } return mastered; }
    double acc(int np, int distract, int filler, int offset, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { Ep e = build(r, np, distract, filler, offset); if (e.tok.length + offset > MAXPOS) return Double.NaN; if (predict(e) == e.ans) ok++; } return (double) ok / N; }
    static String f3(double x) { return Double.isNaN(x) ? "NA" : String.format(Locale.US, "%.3f", x); }
    /** grille d'évaluation : chaque facteur varié seul autour de la base (np 4, 0 distracteur, 0 remplissage, décalage 0). */
    String grid() { StringBuilder sb = new StringBuilder(); int N = 300;
        sb.append("NP (longueur 1+4np+3)"); for (int np = 1; np <= 8; np++) sb.append(" np").append(np).append("=").append(f3(acc(np, 0, 0, 0, N, 200 + np))); sb.append('\n');
        sb.append("DISTRACTEURS (np4, SEP apres chaque paire)"); for (int d : new int[] { 0, 1, 2, 3 }) sb.append(" d").append(d).append("=").append(f3(acc(4, d, 0, 0, N, 300 + d))); sb.append('\n');
        sb.append("DISTANCE_REQUETE (np4, SEP avant QRY)"); for (int f : new int[] { 0, 4, 8, 16 }) sb.append(" f").append(f).append("=").append(f3(acc(4, 0, f, 0, N, 400 + f))); sb.append('\n');
        sb.append("DECALAGE_POSITION (np4, longueur 20 inchangee)"); for (int o : new int[] { 0, 4, 8, 16, 32 }) sb.append(" o").append(o).append("=").append(f3(acc(4, 0, 0, o, N, 500 + o))); sb.append('\n');
        sb.append("LONGUEUR_SEULE (np3 + remplissage, positions finales 24-40)"); for (int f : new int[] { 0, 8, 12, 16, 24 }) sb.append(" L").append(1 + 12 + f + 3).append("=").append(f3(acc(3, 0, f, 0, N, 600 + f))); sb.append('\n');
        sb.append("NP_A_POSITIONS_VUES (np6-8 decalees vers le debut impossible ; np6-8 avec decalage 0)"); for (int np = 6; np <= 8; np++) sb.append(" np").append(np).append("_L").append(1 + 4 * np + 3).append("=").append(f3(acc(np, 0, 0, 0, N, 700 + np))); sb.append('\n');
        return sb.toString(); }
    /** stabilité du circuit : exactitude np3–5 après perturbation gaussienne relative des poids (σ = 0,01, 0,03). */
    String stability(long seed) { StringBuilder sb = new StringBuilder("STABILITE (np3-5 apres bruit relatif)"); for (double s : new double[] { 0.01, 0.03 }) { List<double[]> saved = new ArrayList<>(); Random r = new Random(seed); for (Param p : ps.all()) { saved.add(p.v.clone()); double n = 0; for (double v : p.v) n += v * v; double sd = Math.sqrt(n / Math.max(1, p.v.length)) * s; for (int i = 0; i < p.v.length; i++) p.v[i] += r.nextGaussian() * sd; }
            double a = 0; for (int np = 3; np <= 5; np++) a += acc(np, 0, 0, 0, 200, 800 + np) / 3; sb.append(" sigma").append(s).append("=").append(f3(a)); int k = 0; for (Param p : ps.all()) System.arraycopy(saved.get(k++), 0, p.v, 0, p.v.length); } return sb.toString(); }

    public static void main(String[] a) { String pos = a[0], regime = a[1]; long seed = Long.parseLong(a[2]); int upd = Integer.parseInt(a[3]); long t0 = System.currentTimeMillis(); MlcGen m = new MlcGen(pos, seed);
        System.out.println("MLCGEN pos=" + pos + " regime=" + regime + " graine=" + seed + " upd=" + upd + " params=" + m.ps.count()); int ms = m.train(regime, upd, seed, 250); System.out.println("MAITRISE_np3-5 (maj.)=" + ms + " secs=" + (System.currentTimeMillis() - t0) / 1000);
        System.out.print(m.grid()); System.out.println(m.stability(seed + 3)); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
