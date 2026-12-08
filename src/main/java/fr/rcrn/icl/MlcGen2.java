package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — MLC-GEN2 : confirmation indépendante de la généralisation associative (PREREGISTRATION_V21_MLCGEN2.md). Tâche de type MLC-S1 : paires clé/valeur, requête, réponse.
 * <p>Encodages de position (seul facteur architectural varié ; même tronc à 4 blocs, D = 64, 4 têtes) :
 * ABS (plongement absolu appris), REL (biais d'attention relatif appris par tête sur classes de distance i−j : 0…7 individuelles, 8–15, ≥ 16 ; pas de plongement absolu),
 * NOPE (aucun encodage explicite ; seul le masque causal).
 * <p>Objectifs : M0 (réponse + perte prédictive sur le second élément de chaque paire) ; M3 (M0 + objectifs intermédiaires MANUELS : au second élément de chaque paire, prédire le
 * premier ; à la position de réponse, prédire le mot interrogé) — référence diagnostique.
 * <p>Mondes (format de surface et identité des jetons) : F1 « clé = valeur ; », F2 « valeur = clé ; » (la valeur précède la clé), F3 « clé valeur ; » (sans « = ») ;
 * jetons mots/couleurs réétiquetés par monde (monde 0 = étiquetage d'origine). Entraînement : np 2–5, sans intercalaires, départ en position 0.
 * <p>Facteurs d'évaluation séparés : nombre de paires (1–8 ; 6–8 jamais vus), positions absolues inédites (décalage de départ, longueur inchangée), distance clé–valeur
 * (intercalaires entre les deux éléments), longueur du contexte (intercalaires avant la requête), distracteurs (intercalaires après chaque paire), permutation des associations
 * (ordre des paires permuté : réponse inchangée ; valeurs de deux paires échangées : la réponse suit).
 */
public final class MlcGen2 {
    static final int D = AbsNet.D, MAXPOS = 128, VOC = MlcS1Rep.VOC, NB = 10, NW = MlcS1Rep.NW, NC = MlcS1Rep.NC;
    static int bucket(int dist) { return dist < 8 ? dist : dist < 16 ? 8 : 9; }

    // ---------------------------------------------------------------- monde et épisodes
    final int format; final int[] wordTok = new int[NW], colTok = new int[NC];
    static final class Ep { int[] tok; int ans, ansPos, offset, qi; int[] pw, pc, order; List<int[]> pairs = new ArrayList<>(); }
    /** pairs : {position du 1er élément, position du 2e élément}. */
    Ep render(int[] pw, int[] pc, int[] order, int qi, int kvGap, int distract, int filler, int offset) { List<Integer> t = new ArrayList<>(); t.add(MlcS1Rep.BOS); Ep e = new Ep();
        for (int i : order) { int first = format == 2 ? colTok[pc[i]] : wordTok[pw[i]], second = format == 2 ? wordTok[pw[i]] : colTok[pc[i]]; int p1 = t.size(); t.add(first); for (int g = 0; g < kvGap; g++) t.add(MlcS1Rep.SEP); if (format != 3) t.add(MlcS1Rep.EQ); int p2 = t.size(); t.add(second); t.add(MlcS1Rep.SEP); for (int d = 0; d < distract; d++) t.add(MlcS1Rep.SEP); e.pairs.add(new int[] { p1, p2 }); }
        for (int f = 0; f < filler; f++) t.add(MlcS1Rep.SEP); t.add(MlcS1Rep.QRY); t.add(wordTok[pw[qi]]); t.add(MlcS1Rep.ANS);
        e.tok = t.stream().mapToInt(i -> i).toArray(); e.ansPos = e.tok.length - 1; e.ans = colTok[pc[qi]]; e.offset = offset; e.pw = pw; e.pc = pc; e.order = order; e.qi = qi; return e; }
    Ep draw(Random r, int np, int kvGap, int distract, int filler, int offset) { List<Integer> ws = new ArrayList<>(); for (int i = 0; i < NW; i++) ws.add(i); Collections.shuffle(ws, r); int[] pw = new int[np], pc = new int[np], ord = new int[np]; for (int i = 0; i < np; i++) { pw[i] = ws.get(i); pc[i] = r.nextInt(NC); ord[i] = i; } return render(pw, pc, ord, r.nextInt(np), kvGap, distract, filler, offset); }

    // ---------------------------------------------------------------- modèle
    static final class Blk { final LayerNormLayer l1, l2; final ContextualAttention at; final Mlp ff; final boolean rel;
        Blk(ParamStore ps, String n, boolean rel, Random r) { this.rel = rel; l1 = new LayerNormLayer(ps, n + ".l1", D); l2 = new LayerNormLayer(ps, n + ".l2", D); at = new ContextualAttention(ps, n + ".at", D, 4, NB, rel, false, r); ff = new Mlp(ps, n + ".ff", D, 256, D, r); }
        Mat fwd(Mat x, double[][] mask, double[][][] relF) { Mat h = l1.forward(x); x = Ops.add(x, at.forward(h, h, rel ? relF : null, null, null, null, mask).out); return Ops.add(x, ff.forward(l2.forward(x))); } }
    final String pos, obj; final ParamStore ps = new ParamStore(); final Embedding tok, pe; final Blk[] blk; final Linear out, aux;
    MlcGen2(int format, long world, String pos, String obj, long seed) { this.format = format; this.pos = pos; this.obj = obj;
        List<Integer> w = new ArrayList<>(), c = new ArrayList<>(); for (int i = 0; i < NW; i++) w.add(MlcS1Rep.W0 + i); for (int i = 0; i < NC; i++) c.add(MlcS1Rep.C0 + i);
        if (world > 0) { List<Integer> all = new ArrayList<>(w); all.addAll(c); Collections.shuffle(all, new Random(world * 7907 + format)); w = new ArrayList<>(all.subList(0, NW)); c = new ArrayList<>(all.subList(NW, NW + NC)); }
        for (int i = 0; i < NW; i++) wordTok[i] = w.get(i); for (int i = 0; i < NC; i++) colTok[i] = c.get(i);
        // même flux d'initialisation pour tous les modes ; le plongement de position n'est enregistré (donc entraîné et utilisé) que pour ABS
        Random r = new Random(seed * 131 + 11); tok = new Embedding(ps, "tok", VOC, D, r); pe = new Embedding(pos.equals("ABS") ? ps : new ParamStore(), "pos", MAXPOS, D, r);
        blk = new Blk[4]; for (int i = 0; i < 4; i++) blk[i] = new Blk(ps, "b" + i, pos.equals("REL"), r); out = new Linear(ps, "out", D, VOC, r); aux = new Linear(ps, "aux", D, VOC, r); }
    static double[][][] relFeatures(int n) { double[][][] f = new double[NB][n][n]; for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) f[bucket(i - j)][i][j] = 1; return f; }
    Mat hidden(Ep e) { int n = e.tok.length; Mat x = tok.lookup(e.tok); if (pos.equals("ABS")) { int[] p = new int[n]; for (int i = 0; i < n; i++) p[i] = Math.min(MAXPOS - 1, e.offset + i); x = Ops.add(x, pe.lookup(p)); }
        double[][] mk = AbsNet.causal(n); double[][][] rf = pos.equals("REL") ? relFeatures(n) : null; for (Blk b : blk) x = b.fwd(x, mk, rf); return x; }
    static int[] ia(List<Integer> l) { return l.stream().mapToInt(i -> i).toArray(); }
    Mat loss(Ep e) { Mat h = hidden(e); Mat l = Ops.crossEntropyRows(out.forward(Ops.sliceRows(h, e.ansPos, e.ansPos + 1)), new int[] { e.ans });
        List<Integer> oP = new ArrayList<>(), oT = new ArrayList<>(), aP = new ArrayList<>(), aT = new ArrayList<>(); for (int[] pr : e.pairs) { oP.add(pr[1] - 1); oT.add(e.tok[pr[1]]); aP.add(pr[1]); aT.add(e.tok[pr[0]]); }
        l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(out.forward(Ops.gatherRows(h, ia(oP))), ia(oT)), MlcS1Rep.W_OBS));
        if (obj.equals("M3")) { aP.add(e.ansPos); aT.add(e.tok[e.ansPos - 1]); l = Ops.add(l, Ops.scale(Ops.crossEntropyRows(aux.forward(Ops.gatherRows(h, ia(aP))), ia(aT)), MlcS1Rep.W_AUX)); } return l; }
    int predict(Ep e) { Tape.reset(); return MlcS1Rep.argmax(out.forward(Ops.sliceRows(hidden(e), e.ansPos, e.ansPos + 1)), 0); }

    // ---------------------------------------------------------------- entraînement et évaluation
    double acc(int np, int kvGap, int distract, int filler, int offset, int N, long seed) { Random r = new Random(seed); int ok = 0; for (int i = 0; i < N; i++) { Ep e = draw(r, np, kvGap, distract, filler, offset); if (e.tok.length + offset > MAXPOS) return Double.NaN; if (predict(e) == e.ans) ok++; } return (double) ok / N; }
    /** {maîtrise stable, première maîtrise} : np3–5 ≥ 0,95 sur 200 épisodes chacun ; stable = deux évaluations consécutives (valeur = la première des deux) ; earlyStop : arrêt à la maîtrise stable. */
    int[] train(int upd, long seed, int every, boolean earlyStop) { Random r = new Random(seed * 104729L + 9); int first = -1, stable = -1, streak = 0;
        for (int st = 0; st < upd; st++) { ps.zeroGrad(); for (int b = 0; b < 32; b++) { Tape.reset(); Tape.backward(loss(draw(r, 2 + r.nextInt(4), 0, 0, 0, 0))); } ps.scaleGrad(1.0 / 32); ps.clipGlobalNorm(1.0); ps.adamStep(1e-3 * Math.min(1.0, (st + 1) / 100.0));
            if ((st + 1) % every == 0) { double a3 = acc(3, 0, 0, 0, 0, 200, 103), a4 = acc(4, 0, 0, 0, 0, 200, 104), a5 = acc(5, 0, 0, 0, 0, 200, 105); boolean ok = a3 >= 0.95 && a4 >= 0.95 && a5 >= 0.95;
                if (ok) { if (first < 0) first = st + 1; streak++; if (streak == 2 && stable < 0) stable = st + 1 - every; } else streak = 0;
                System.out.printf(Locale.US, "ACC upd=%d np3=%.3f np4=%.3f np5=%.3f%n", st + 1, a3, a4, a5); if (earlyStop && stable > 0) break; } } return new int[] { stable, first }; }
    /** permutation : ordre des paires permuté → réponse inchangée ; valeurs de la paire interrogée et d'une autre échangées (si différentes) → la réponse suit. */
    double[] permutation(int np, int N, long seed) { Random r = new Random(seed); int same = 0, follow = 0, nf = 0; for (int i = 0; i < N; i++) { Ep e = draw(r, np, 0, 0, 0, 0); int a = predict(e); int[] ord = e.order.clone(); for (int k = ord.length - 1; k > 0; k--) { int j = r.nextInt(k + 1); int t = ord[k]; ord[k] = ord[j]; ord[j] = t; } if (predict(render(e.pw, e.pc, ord, e.qi, 0, 0, 0, 0)) == a) same++;
            int o = (e.qi + 1 + r.nextInt(np - 1)) % np; if (e.pc[o] == e.pc[e.qi]) continue; int[] pc = e.pc.clone(); pc[o] = e.pc[e.qi]; pc[e.qi] = e.pc[o]; Ep f = render(e.pw, pc, e.order, e.qi, 0, 0, 0, 0); nf++; if (predict(f) == f.ans) follow++; } return new double[] { (double) same / N, nf == 0 ? Double.NaN : (double) follow / nf }; }
    static String f3(double x) { return Double.isNaN(x) ? "NA" : String.format(Locale.US, "%.3f", x); }
    String grid() { StringBuilder sb = new StringBuilder(); int N = 300;
        sb.append("NP"); for (int np = 1; np <= 8; np++) sb.append(" np").append(np).append("=").append(f3(acc(np, 0, 0, 0, 0, N, 200 + np))); sb.append('\n');
        sb.append("POSITIONS_INEDITES (np4, longueur inchangee, decalage de depart)"); for (int o : new int[] { 0, 8, 16, 32, 64 }) sb.append(" o").append(o).append("=").append(f3(acc(4, 0, 0, 0, o, N, 300 + o))); sb.append('\n');
        sb.append("LONGUEUR_CONTEXTE (np3, intercalaires avant la requete)"); for (int f : new int[] { 0, 8, 12, 16, 24 }) sb.append(" f").append(f).append("=").append(f3(acc(3, 0, 0, f, 0, N, 400 + f))); sb.append('\n');
        sb.append("DISTANCE_CLE_VALEUR (np4, intercalaires entre les deux elements)"); for (int g : new int[] { 0, 1, 2, 4 }) sb.append(" g").append(g).append("=").append(f3(acc(4, g, 0, 0, 0, N, 500 + g))); sb.append('\n');
        sb.append("DISTRACTEURS (np4, intercalaires apres chaque paire)"); for (int d : new int[] { 0, 1, 2, 3 }) sb.append(" d").append(d).append("=").append(f3(acc(4, 0, d, 0, 0, N, 600 + d))); sb.append('\n');
        sb.append("NP_ET_DECALAGE (np6-8 a partir de la position 16)"); for (int np = 6; np <= 8; np++) sb.append(" np").append(np).append("=").append(f3(acc(np, 0, 0, 0, 16, N, 700 + np))); sb.append('\n');
        double[] p4 = permutation(4, N, 801), p7 = permutation(7, N, 802); sb.append("PERMUTATION np4_ordre_inchange=").append(f3(p4[0])).append(" np4_echange_suit=").append(f3(p4[1])).append(" np7_ordre_inchange=").append(f3(p7[0])).append(" np7_echange_suit=").append(f3(p7[1])).append('\n');
        return sb.toString(); }

    /** usage : MlcGen2 <ABS|REL|NOPE> <M0|M3> <format 1-3> <monde> <graine> <maj> [dev] */
    public static void main(String[] a) { String pos = a[0], obj = a[1]; int fmt = Integer.parseInt(a[2]); long world = Long.parseLong(a[3]), seed = Long.parseLong(a[4]); int upd = Integer.parseInt(a[5]); boolean dev = a.length > 6 && a[6].equals("dev"); long t0 = System.currentTimeMillis();
        MlcGen2 m = new MlcGen2(fmt, world, pos, obj, seed); System.out.println("MLCGEN2 pos=" + pos + " obj=" + obj + " format=F" + fmt + " monde=" + world + " graine=" + seed + " upd=" + upd + " mode=" + (dev ? "developpement" : "confirmation") + " params=" + m.ps.count());
        int[] ms = m.train(upd, seed, 250, dev); System.out.println("MAITRISE stable=" + ms[0] + " premiere=" + ms[1] + " secs=" + (System.currentTimeMillis() - t0) / 1000);
        if (!dev) System.out.print(m.grid()); System.out.println("TOTAL_SECS " + (System.currentTimeMillis() - t0) / 1000); }
}
