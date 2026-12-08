package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V21 — MEM-01 : factorisation associative / procédurale (PREREGISTRATION_V21_MEM01.md). Entrée : instrument relation × opération (RelComp), partitions diagnostiques NOUVELLES E1–E4 (indépendantes de C1–C4, D1, D2).
 * Interface : zRelation = AssociativeEncoder(entrées) (K=4 emplacements, représentation riche), zOperation = ProceduralEncoder(opération) (1 vecteur), zRésultat = LearnedTransformation(zRelation, zOperation) (FiLM : l'embedding d'opération module une transformation neuronale),
 * réponse = Decoder(zRésultat). Aucun résultat intermédiaire fourni ; aucune fonction ID/NEG/SWP codée ; tous les composants sont appris.
 * Conditions : M0 plat (RelComp2.FlatM), M1 CNet v2 monolithique (cn2L4), M2 encodeur partagé + têtes spécialisées, M3 deux systèmes à paramètres distincts voyant toute la séquence, M4 séparation des rôles imposée (le système associatif ne reçoit PAS le jeton d'opération,
 * le système procédural ne reçoit QUE le jeton d'opération), M5 routage appris (porte sigmoïde par jeton, sans séparation sémantique fournie), M6 deux modules de capacité comparable, sans asymétrie de rôle ni conditionnement (fusion par concaténation).
 */
public final class RelMem {
    // ---------- partitions diagnostiques indépendantes ----------
    static final String[] PN = { "E1", "E2", "E3", "E4" };
    static final int[][] PS = { { 0, 1, 3 }, { 2, 4, 5 }, { 0, 2, 3 }, { 1, 4, 5 } };
    static int part(String n) { for (int i = 0; i < PN.length; i++) if (PN[i].equals(n)) return i; throw new IllegalArgumentException("partition inconnue ou interdite : " + n); }
    static boolean heldNeg(int p, int r) { for (int q : PS[p]) if (q == r) return true; return false; }
    static boolean held(int p, int r, int o) { return o != RelComp.ID && (o == RelComp.NEG) == heldNeg(p, r); }
    static List<int[]> cells(int p, boolean heldOnes) { List<int[]> l = new ArrayList<>(); for (int r = 0; r < RelComp.NR; r++) for (int o = 0; o < RelComp.NO; o++) if (held(p, r, o) == heldOnes) l.add(new int[] { r, o }); return l; }
    static RelComp.Data data(int p, int pool, int nTest) {
        RelComp.Data d = new RelComp.Data(); for (int[] c : cells(p, false)) { Random r = new Random(1000 + c[0] * 10 + c[1]); Set<String> keys = new HashSet<>(); while (keys.size() < pool) { RelComp.Inst s = RelComp.gen(r, c[0], c[1]); if (keys.add(s.key())) d.train.add(s); }
            Random q = new Random(5000 + c[0] * 10 + c[1]); int k = 0; while (k < nTest) { RelComp.Inst s = RelComp.gen(q, c[0], c[1]); if (keys.contains(s.key())) continue; d.iid.add(s); k++; } }
        for (int[] c : cells(p, true)) { Random q = new Random(9000 + c[0] * 10 + c[1]); for (int k = 0; k < nTest; k++) d.comp.add(RelComp.gen(q, c[0], c[1])); }
        for (int[] c : cells(p, true)) { Random q = new Random(13000 + c[0] * 10 + c[1]); int k = 0; while (k < nTest / 2) { RelComp.Inst s = RelComp.gen(q, c[0], c[1]); RelComp.Inst b = RelComp.copy(s); b.op = RelComp.ID; b.label = RelComp.oracle(b); if (b.label == s.label) continue; d.cfComp.add(new RelComp.Inst[] { s, b }); k++; } }
        for (int[] c : cells(p, false)) if (c[1] != RelComp.ID) { Random q = new Random(17000 + c[0] * 10 + c[1]); int k = 0; while (k < nTest / 2) { RelComp.Inst s = RelComp.gen(q, c[0], c[1]); RelComp.Inst b = RelComp.copy(s); b.op = RelComp.ID; b.label = RelComp.oracle(b); if (b.label == s.label) continue; d.cfIid.add(new RelComp.Inst[] { s, b }); k++; } }
        return d;
    }
    // ---------- modèles ----------
    static abstract class Mod extends RelComp2.M {
        abstract Mat[] enc(int[] t);                 // {zRelation (K×d), zOperation (1×d)}
        abstract Mat dec(Mat zRel, Mat zOp);
        Mat logits(int[] t) { Mat[] z = enc(t); return dec(z[0], z[1]); }
    }
    static final class Blk { final LayerNormLayer l1, l2; final ContextualAttention at; final Mlp ff;
        Blk(ParamStore ps, String n, int d, int dff, Random r) { l1 = new LayerNormLayer(ps, n + ".l1", d); l2 = new LayerNormLayer(ps, n + ".l2", d); at = new ContextualAttention(ps, n + ".at", d, 4, 0, false, false, r); ff = new Mlp(ps, n + ".ff", d, dff, d, r); }
        Mat fwd(Mat x) { Mat h = l1.forward(x); x = Ops.add(x, at.forward(h, h, null, null, null, null, null).out); return Ops.add(x, ff.forward(l2.forward(x))); } }
    static final class Enc { final Embedding tok, pos; final Blk[] bl; final LayerNormLayer lnf;
        Enc(ParamStore ps, String n, int d, int dff, int L, Random r) { tok = new Embedding(ps, n + ".tok", Rel.VOCAB, d, r); pos = new Embedding(ps, n + ".pos", 16, d, r); bl = new Blk[L]; for (int i = 0; i < L; i++) bl[i] = new Blk(ps, n + ".b" + i, d, dff, r); lnf = new LayerNormLayer(ps, n + ".lnf", d); }
        Mat fwd(int[] t, int[] sel, Mat gate) { if (sel == null) sel = RelComp2.range(t.length); int[] tt = new int[sel.length]; for (int i = 0; i < sel.length; i++) tt[i] = t[sel[i]]; Mat x = Ops.add(tok.lookup(tt), pos.lookup(sel)); if (gate != null) x = Ops.mul(x, gate); for (Blk b : bl) x = b.fwd(x); return lnf.forward(x); } }
    static final class Pool { final Param q; final LayerNormLayer lq, lx, lo; final ContextualAttention at; final Mlp ff;
        Pool(ParamStore ps, String n, int K, int d, int dff, Random r) { q = ps.add(Param.normal(n + ".q", K, d, 0.5, r)); lq = new LayerNormLayer(ps, n + ".lq", d); lx = new LayerNormLayer(ps, n + ".lx", d); lo = new LayerNormLayer(ps, n + ".lo", d); at = new ContextualAttention(ps, n + ".at", d, 4, 0, false, false, r); ff = new Mlp(ps, n + ".ff", d, dff, d, r); }
        Mat fwd(Mat x) { Mat o = Ops.add(q, at.forward(lq.forward(q), lx.forward(x), null, null, null, null, null).out); return Ops.add(o, ff.forward(lo.forward(o))); } }
    /** Transformation apprise : couches [auto-attention entre emplacements ; FF modulé (FiLM) par zOp] ; sans conditionnement (M6) : mêmes couches sans modulation. */
    static final class Trans { final int L, d; final boolean cond; final LayerNormLayer[] la, lf; final ContextualAttention[] sa; final Linear[] film; final Mlp[] ff;
        Trans(ParamStore ps, String n, int d, int dff, int L, boolean cond, Random r) { this.L = L; this.d = d; this.cond = cond; la = new LayerNormLayer[L]; lf = new LayerNormLayer[L]; sa = new ContextualAttention[L]; film = new Linear[L]; ff = new Mlp[L];
            for (int i = 0; i < L; i++) { la[i] = new LayerNormLayer(ps, n + ".la" + i, d); lf[i] = new LayerNormLayer(ps, n + ".lf" + i, d); sa[i] = new ContextualAttention(ps, n + ".sa" + i, d, 4, 0, false, false, r); ff[i] = new Mlp(ps, n + ".ff" + i, d, dff, d, r); if (cond) film[i] = new Linear(ps, n + ".film" + i, d, 2 * d, r); } }
        Mat fwd(Mat h, Mat zOp) { for (int i = 0; i < L; i++) { Mat a = la[i].forward(h); h = Ops.add(h, sa[i].forward(a, a, null, null, null, null, null).out); Mat nrm = lf[i].forward(h);
                if (cond) { Mat gb = film[i].forward(zOp); Mat g = Ops.sliceCols(gb, 0, d), b = Ops.sliceCols(gb, d, 2 * d); nrm = Ops.addRow(Ops.add(nrm, Ops.mul(nrm, Ops.repeatRows(g, h.r))), b); } h = Ops.add(h, ff[i].forward(nrm)); } return h; } }
    /** Échange bidirectionnel entre les deux systèmes : le système associatif lit la représentation procédurale et réciproquement (attention croisée + FF, résiduel). */
    static final class Exch { final LayerNormLayer ln1, ln2, ln3, ln4; final ContextualAttention a2r, r2o; final Mlp ffr, ffo;
        Exch(ParamStore ps, String n, int d, int dff, Random r) { ln1 = new LayerNormLayer(ps, n + ".l1", d); ln2 = new LayerNormLayer(ps, n + ".l2", d); ln3 = new LayerNormLayer(ps, n + ".l3", d); ln4 = new LayerNormLayer(ps, n + ".l4", d); a2r = new ContextualAttention(ps, n + ".o2r", d, 4, 0, false, false, r); r2o = new ContextualAttention(ps, n + ".r2o", d, 4, 0, false, false, r); ffr = new Mlp(ps, n + ".ffr", d, dff, d, r); ffo = new Mlp(ps, n + ".ffo", d, dff, d, r); }
        Mat[] fwd(Mat zr, Mat zo) { Mat nr = Ops.add(zr, a2r.forward(ln1.forward(zr), ln2.forward(zo), null, null, null, null, null).out); nr = Ops.add(nr, ffr.forward(ln1.forward(nr))); Mat no = Ops.add(zo, r2o.forward(ln3.forward(zo), ln4.forward(zr), null, null, null, null, null).out); no = Ops.add(no, ffo.forward(ln3.forward(no))); return new Mat[] { nr, no }; } }
    static final class Two extends Mod {
        final String v; final int d = 64, K = 4; final Enc ea, ep; final Pool pa, pp; final Trans tr; final LayerNormLayer lnf; final Linear head; final Embedding gt, gp;
        final LatentReasoning.Cfg lc; final int exch; LatentReasoning.Codebook cb; Param pause; Exch[] ex;
        Two(String v, long seed) { this(v, seed, new LatentReasoning.Cfg(), 0); }
        Two(String v, long seed, LatentReasoning.Cfg lc, int exch) {
            this.v = v; this.lc = lc; this.exch = exch; Random r = new Random(seed); ps = new ParamStore(); int dff = 128;
            if (v.equals("M2")) { ea = new Enc(ps, "s.enc", d, dff, 2, r); ep = null; } else { ea = new Enc(ps, "a.enc", d, dff, 2, r); ep = new Enc(ps, "p.enc", d, dff, 1, r); }
            pa = new Pool(ps, "a.pool", K, d, dff, r); pp = new Pool(ps, "p.pool", 1, d, dff, r); tr = new Trans(ps, "t.tr", d, dff, 2, !v.equals("M6"), r); lnf = new LayerNormLayer(ps, "t.lnf", d); head = new Linear(ps, "t.head", d, Rel.VOCAB, r);
            if (v.equals("M5")) { gt = new Embedding(ps, "g.tok", Rel.VOCAB, 1, r); gp = new Embedding(ps, "g.pos", 16, 1, r); } else { gt = null; gp = null; }
            // extensions optionnelles (créées APRÈS le modèle de base, avec un autre flux aléatoire : désactivées ⇒ aucun paramètre en plus, sorties identiques)
            Random q = new Random(seed + 555);
            if (lc.on() && lc.mode == LatentReasoning.Mode.SOFT) cb = new LatentReasoning.Codebook(ps, "l.cb", d, 8, lc.topN, lc.tau, q);
            if (lc.on() && lc.mode == LatentReasoning.Mode.PAUSE) pause = ps.add(Param.normal("l.pause", lc.steps, d, 0.3, q));
            ex = new Exch[exch]; for (int i = 0; i < exch; i++) ex[i] = new Exch(ps, "x.r" + i, d, dff, q);
        }
        Mat gate(int[] t) { Mat g = Ops.sigmoid(Ops.add(gt.lookup(t), gp.lookup(RelComp2.range(t.length)))); double[][] ones = new double[1][d]; Arrays.fill(ones[0], 1.0); return Ops.matmul(g, Ops.constant(ones)); }
        Mat[] enc(int[] t) { Mat[] z = enc0(t); for (Exch e : ex) z = e.fwd(z[0], z[1]); return z; }
        Mat[] enc0(int[] t) {
            switch (v) {
                case "M2": { Mat x = ea.fwd(t, null, null); return new Mat[] { pa.fwd(x), pp.fwd(x) }; }
                case "M3": case "M6": return new Mat[] { pa.fwd(ea.fwd(t, null, null)), pp.fwd(ep.fwd(t, null, null)) };
                case "M4": return new Mat[] { pa.fwd(ea.fwd(t, new int[] { 0, 1, 3, 4, 5, 6, 7, 8, 9 }, null)), pp.fwd(ep.fwd(t, new int[] { 2 }, null)) };
                case "M5": { Mat G = gate(t); double[][] one = new double[t.length][d]; for (double[] x : one) Arrays.fill(x, 1.0); Mat G1 = Ops.sub(Ops.constant(one), G); return new Mat[] { pa.fwd(ea.fwd(t, null, G)), pp.fwd(ep.fwd(t, null, G1)) }; }
                default: throw new IllegalArgumentException(v);
            }
        }
        Mat dec(Mat zr, Mat zo) { Mat h = v.equals("M6") ? Ops.concatRows(Arrays.asList(zr, zo)) : zr; final Mat zf = zo; h = tr.fwd(h, zo); if (lc.on()) h = LatentReasoning.refine(h, st -> tr.fwd(st, zf), lc, cb, pause); return head.forward(lnf.forward(Ops.meanRows(h))); }
    }
    static RelComp2.M model(String arch, long seed) {
        switch (arch) { case "M0": return RelComp4.model("flat", seed); case "M1": return RelComp4.model("cn2L4", seed); case "M1c3": return RelComp4.model("cn3L4", seed); default: break; }
        // suffixes : +C<n> COCONUT, +S<n> Soft (prototypes continus), +P<n> pause, +X<n> tours d'échange bidirectionnel
        String[] f = arch.split("\\+"); LatentReasoning.Cfg lc = new LatentReasoning.Cfg(); int x = 0; for (int i = 1; i < f.length; i++) { int n = Integer.parseInt(f[i].substring(1)); switch (f[i].charAt(0)) { case 'C': lc.mode = LatentReasoning.Mode.COCONUT; lc.steps = n; break; case 'S': lc.mode = LatentReasoning.Mode.SOFT; lc.steps = n; break; case 'P': lc.mode = LatentReasoning.Mode.PAUSE; lc.steps = n; break; case 'X': x = n; break; default: throw new IllegalArgumentException(arch); } }
        return new Two(f[0], seed * 7919 + 13, lc, x);
    }
    // ---------- audits indépendants (sans réseau) ----------
    /** Information suffisante de l'interface : exactitude de Bayes de l'étiquette sachant z (op connue), z ∈ {a, (a,b), ∅}, par cellule ; a = R(x,y), b = R(y,x) sur la propriété pertinente. Monte-Carlo n par cellule (distribution du générateur). */
    static String infoAudit(int n) {
        StringBuilder sb = new StringBuilder(); double[][] byOp = new double[3][3]; int[][] cnt = new int[3][3];
        for (int rel = 0; rel < 6; rel++) for (int op = 0; op < 3; op++) { Random r = new Random(77 + rel * 3 + op); int[][] ta = new int[2][2], tab = new int[4][2], t0 = new int[1][2]; List<int[]> rows = new ArrayList<>();
            for (int i = 0; i < n; i++) { RelComp.Inst s = RelComp.gen(r, rel, op); int p = RelComp.prop(rel); int a = RelComp.R(rel, s.x[p], s.y[p]) ? 1 : 0, b = RelComp.R(rel, s.y[p], s.x[p]) ? 1 : 0; ta[a][s.label]++; tab[a * 2 + b][s.label]++; t0[0][s.label]++; }
            double A = 0, AB = 0, N0 = Math.max(t0[0][0], t0[0][1]); for (int[] x : ta) A += Math.max(x[0], x[1]); for (int[] x : tab) AB += Math.max(x[0], x[1]); byOp[op][0] += A / n; byOp[op][1] += AB / n; byOp[op][2] += N0 / n; cnt[op][0]++; }
        sb.append("exactitude de Bayes selon z (moyenne sur les 6 relations) :\n"); for (int op = 0; op < 3; op++) sb.append(String.format("  op=%s : z=∅ %.3f | z=a (1 bit, R(x,y)) %.3f | z=(a,b) (2 bits) %.3f%n", RelComp.ON[op], byOp[op][2] / 6, byOp[op][0] / 6, byOp[op][1] / 6)); return sb.toString();
    }
    /** Identifiabilité de la composition : famille de 64 hypothèses (une « vue » parmi {ρ, ¬ρ, ρ', ¬ρ'} par opération, partagée entre relations) vs hypothèses par cellule (4 par cellule tenue à part). Retourne {nCohérentesFamille, accCompDeLaPremière, nCohérentesParCellule(log4)}. */
    static double[] idAudit(int p, int n) {
        RelComp.Data d = data(p, 500, n); int consist = 0; double accFirst = -1; for (int h = 0; h < 64; h++) { int[] v = { h % 4, (h / 4) % 4, (h / 16) % 4 }; boolean ok = true; for (RelComp.Inst s : d.train) if (RelComp.view(s, v[s.op]) != s.label) { ok = false; break; }
            if (ok) { consist++; if (accFirst < 0) { int c = 0; for (RelComp.Inst s : d.comp) if (RelComp.view(s, v[s.op]) == s.label) c++; accFirst = (double) c / d.comp.size(); } } }
        int heldFree = cells(p, true).size();   // chaque cellule tenue à part admet 4 vues possibles compatibles avec tout l'entraînement (aucune donnée ne la contraint) : 4^6 hypothèses par cellule
        return new double[] { consist, accFirst, heldFree };
    }
    // ---------- interventions : transplantation d'opération / de relation ----------
    static int ans(Mod m, Mat zr, Mat zo) { Mat o = m.dec(zr, zo); return RelComp2.argmax(o, new int[] { Rel.OK, Rel.FAIL }) == Rel.OK ? 1 : 0; }
    /** mode 0 : op du donneur dans le récepteur ; mode 1 : relation du donneur dans le récepteur ; mode 2 : donneur d'op ID (retrait d'opération). tgtHeld : le résultat attendu tombe dans une cellule tenue à part. strict : récepteur et donneur répondent chacun ≠ attendu (copie du donneur et inertie échouent).
     *  Retour {exactitude, taux de copie de la réponse du donneur (cas où donneur ≠ attendu), taux d'inertie (réponse du récepteur conservée, cas où récepteur ≠ attendu), n}. */
    static double[] transplant(Mod m, int p, int mode, boolean tgtHeld, boolean strict, int n, long seed) {
        Random r = new Random(seed); int ok = 0, copy = 0, copyN = 0, stay = 0, stayN = 0, tot = 0, guard = 0;
        while (tot < n && guard++ < 400000) {
            RelComp.Inst R, D, E; // E : instance dont l'étiquette est la réponse attendue
            if (mode == 1) { int oR = 1 + r.nextInt(2), rD = r.nextInt(6); if (held(p, rD, oR) != tgtHeld) continue; int rR = r.nextInt(6); if (rR == rD || held(p, rR, oR)) continue; int oD = r.nextBoolean() ? RelComp.ID : 3 - oR; if (held(p, rD, oD)) continue; R = RelComp.gen(r, rR, oR); D = RelComp.gen(r, rD, oD); E = RelComp.copy(D); E.op = oR; E.label = RelComp.oracle(E); }
            else { int oD = mode == 2 ? RelComp.ID : 1 + r.nextInt(2); int rR = r.nextInt(6); if (mode != 2 && held(p, rR, oD) != tgtHeld) continue; if (mode == 2 && tgtHeld) continue; int oR = mode == 2 ? 1 + r.nextInt(2) : (r.nextBoolean() ? RelComp.ID : 3 - oD); if (held(p, rR, oR) || oR == oD) continue; int rD = r.nextInt(6); if (rD == rR || held(p, rD, oD)) continue;
                R = RelComp.gen(r, rR, oR); D = RelComp.gen(r, rD, oD); E = RelComp.copy(R); E.op = oD; E.label = RelComp.oracle(E); }
            if (strict && !(R.label == D.label && R.label != E.label)) continue; if (!strict && R.label == E.label && D.label == E.label && r.nextInt(4) != 0) continue;   // le non strict sous-échantillonne les cas où rien ne distingue
            Tape.reset(); Mat[] zR = m.enc(RelComp.enc(R, 0, false)), zD = m.enc(RelComp.enc(D, 0, false)); int o = mode == 1 ? ans(m, zD[0], zR[1]) : ans(m, zR[0], zD[1]); tot++; if (o == E.label) ok++; if (D.label != E.label) { copyN++; if (o == D.label) copy++; } if (R.label != E.label) { stayN++; if (o == R.label) stay++; }
        }
        return new double[] { tot == 0 ? Double.NaN : (double) ok / tot, copyN == 0 ? Double.NaN : (double) copy / copyN, stayN == 0 ? Double.NaN : (double) stay / stayN, tot };
    }
    static String transplantReport(Mod m, int p, int n) {
        StringBuilder sb = new StringBuilder(); String[] nm = { "OP", "REL", "OPID" }; for (int mode = 0; mode < 3; mode++) for (int h = 0; h < 2; h++) { if (mode == 2 && h == 1) continue; boolean held = h == 1; double[] a = transplant(m, p, mode, held, false, n, 100 + mode * 10 + h), s = transplant(m, p, mode, held, true, n, 200 + mode * 10 + h);
            sb.append(String.format("TRANSPLANT %s_%s : tout=%.3f (copieDonneur %.2f, inertie %.2f) | strict=%.3f (copieDonneur %.2f, inertie %.2f) n=%d/%d%n", nm[mode], mode == 2 ? "seen" : held ? "tenue" : "vue", a[0], a[1], a[2], s[0], s[1], s[2], (int) a[3], (int) s[3])); } return sb.toString();
    }
    /** Sondes linéaires (régression logistique multiclasse, descente de gradient) sur zRelation moyennée et zOp, entraînées sur cellules d'entraînement, testées sur cellules tenues à part. Informatif seulement (une sonde ≠ factorisation). */
    static String probes(Mod m, int p, int n) {
        Random r = new Random(555); List<RelComp.Inst> tr = new ArrayList<>(), te = new ArrayList<>(); List<int[]> tc = cells(p, false), hc = cells(p, true); for (int i = 0; i < n; i++) { int[] c = tc.get(r.nextInt(tc.size())); tr.add(RelComp.gen(r, c[0], c[1])); } for (int i = 0; i < n / 2; i++) { int[] c = hc.get(r.nextInt(hc.size())); te.add(RelComp.gen(r, c[0], c[1])); }
        double[][][] F = new double[2][2][]; String[] fn = { "zRel", "zOp" }, tn = { "op", "a=R(x,y)", "b=R(y,x)" }; double[][][] X = new double[2][][], Xt = new double[2][][]; for (int k = 0; k < 2; k++) { X[k] = new double[tr.size()][]; Xt[k] = new double[te.size()][]; }
        for (int i = 0; i < tr.size(); i++) { Tape.reset(); Mat[] z = m.enc(RelComp.enc(tr.get(i), 0, false)); X[0][i] = Ops.meanRows(z[0]).copyOfRow(0); X[1][i] = z[1].copyOfRow(0); } for (int i = 0; i < te.size(); i++) { Tape.reset(); Mat[] z = m.enc(RelComp.enc(te.get(i), 0, false)); Xt[0][i] = Ops.meanRows(z[0]).copyOfRow(0); Xt[1][i] = z[1].copyOfRow(0); }
        StringBuilder sb = new StringBuilder("PROBES (test sur cellules tenues à part ; majoritaire entre parenthèses) :"); for (int k = 0; k < 2; k++) for (int t = 0; t < 3; t++) { int C = t == 0 ? 3 : 2; int[] ytr = new int[tr.size()], yte = new int[te.size()]; for (int i = 0; i < tr.size(); i++) ytr[i] = tgt(tr.get(i), t); for (int i = 0; i < te.size(); i++) yte[i] = tgt(te.get(i), t);
            int[] cn = new int[C]; for (int y : yte) cn[y]++; int mj = 0; for (int c : cn) mj = Math.max(mj, c); sb.append(String.format(" %s→%s %.2f(%.2f)", fn[k], tn[t], logreg(X[k], ytr, Xt[k], yte, C), (double) mj / yte.length)); } return sb.toString();
    }
    static int tgt(RelComp.Inst s, int t) { if (t == 0) return s.op; int p = RelComp.prop(s.rel); return (t == 1 ? RelComp.R(s.rel, s.x[p], s.y[p]) : RelComp.R(s.rel, s.y[p], s.x[p])) ? 1 : 0; }
    static double logreg(double[][] X, int[] y, double[][] Xt, int[] yt, int C) {
        int N = X.length, D = X[0].length; double[] mu = new double[D], sd = new double[D]; for (double[] x : X) for (int j = 0; j < D; j++) mu[j] += x[j] / N; for (double[] x : X) for (int j = 0; j < D; j++) sd[j] += (x[j] - mu[j]) * (x[j] - mu[j]) / N; for (int j = 0; j < D; j++) sd[j] = Math.sqrt(sd[j]) + 1e-6;
        double[][] W = new double[C][D + 1]; for (int ep = 0; ep < 300; ep++) { double[][] g = new double[C][D + 1]; for (int i = 0; i < N; i++) { double[] z = new double[C]; double mx = -1e9; for (int c = 0; c < C; c++) { double s = W[c][D]; for (int j = 0; j < D; j++) s += W[c][j] * (X[i][j] - mu[j]) / sd[j]; z[c] = s; mx = Math.max(mx, s); } double Z = 0; for (int c = 0; c < C; c++) { z[c] = Math.exp(z[c] - mx); Z += z[c]; }
                for (int c = 0; c < C; c++) { double e = z[c] / Z - (y[i] == c ? 1 : 0); for (int j = 0; j < D; j++) g[c][j] += e * (X[i][j] - mu[j]) / sd[j]; g[c][D] += e; } } for (int c = 0; c < C; c++) for (int j = 0; j <= D; j++) W[c][j] -= 0.5 * g[c][j] / N + 1e-3 * (j < D ? W[c][j] : 0); }
        int ok = 0; for (int i = 0; i < Xt.length; i++) { int b = 0; double bs = -1e18; for (int c = 0; c < C; c++) { double s = W[c][D]; for (int j = 0; j < D; j++) s += W[c][j] * (Xt[i][j] - mu[j]) / sd[j]; if (s > bs) { bs = s; b = c; } } if (b == yt[i]) ok++; } return (double) ok / Xt.length;
    }
    // ---------- entraînement et évaluation ----------
    static void run(String pn, String arch, long seed, int total, int pool, int batch, double lr, String out) throws IOException {
        int p = part(pn); RelComp.Data d = data(p, pool, 300); RelComp2.M m = model(arch, seed); List<RelComp2.Ex> tr = new ArrayList<>(); for (RelComp.Inst s : d.train) tr.add(RelComp2.fromInst(s, false));
        Random ev = new Random(4321); List<RelComp.Inst> trS = new ArrayList<>(), iiS = new ArrayList<>(); for (int i : RelComp2.sub(d.train.size(), 1500, ev)) trS.add(d.train.get(i)); for (int i : RelComp2.sub(d.iid.size(), 1200, ev)) iiS.add(d.iid.get(i)); List<RelComp.Inst[]> cfI = d.cfIid.subList(0, Math.min(600, d.cfIid.size()));
        Random r = new Random(seed * 104729L + p); int steps = total / batch; long t0 = System.nanoTime(); int ex = 0, mark = 0; int[] marks = { 25000, 50000, 100000, 150000, 200000, 300000 }; double win = 0; int wn = 0; int firstOk = -1;
        System.out.printf("PARAMS %d part=%s arch=%s seed=%d total=%d pool=%d batch=%d lr=%.4g%n", m.params(), pn, arch, seed, total, pool, batch, lr);
        for (int st = 0; st < steps; st++) {
            double l = lr * Math.min(1.0, (st + 1) / 100.0); m.ps.zeroGrad(); double bl = 0;
            for (int b = 0; b < batch; b++) { RelComp2.Ex e = tr.get(r.nextInt(tr.size())); Tape.reset(); Mat loss = Ops.crossEntropyRows(m.logits(e.tok), new int[] { e.target }); bl += loss.scalar(); Tape.backward(loss); }
            m.ps.scaleGrad(1.0 / batch); m.ps.clipGlobalNorm(1.0); if (!m.ps.allFinite()) throw new IllegalStateException("non fini"); m.ps.adamStep(l); win += bl / batch; wn++; ex += batch;
            if (mark < marks.length && ex >= marks[mark] && marks[mark] <= total) { int ji = 0; for (RelComp.Inst[] q : cfI) if (RelComp2.okI(m, q[0], false) && RelComp2.okI(m, q[1], false)) ji++; double ta = RelComp2.accI(m, trS, false), ia = RelComp2.accI(m, iiS, false); if (firstOk < 0 && ta >= 0.97 && ia >= 0.95) firstOk = ex;
                System.out.printf("EV ex=%d secs=%.0f loss_fenetre=%.4f TRAIN=%.3f IID=%.3f CF_IID=%.3f%n", ex, (System.nanoTime() - t0) / 1e9, win / wn, ta, ia, (double) ji / cfI.size()); win = 0; wn = 0; mark++; }
        }
        double trainSecs = (System.nanoTime() - t0) / 1e9; System.out.println("FINAL " + RelComp2.mainEval(m, d.train.subList(0, Math.min(4800, d.train.size())), d.iid, d.comp, d.cfIid, d.cfComp, false)); System.out.println("EXEMPLES_JUSQU_A_MAITRISE(TRAIN≥0,97 et IID≥0,95 aux jalons)=" + firstOk);
        StringBuilder sb = new StringBuilder(); for (int[] c : cells(p, true)) { int ok = 0, n = 0; for (RelComp.Inst s : d.comp) if (s.rel == c[0] && s.op == c[1]) { n++; if (RelComp2.okI(m, s, false)) ok++; } sb.append(String.format("%s_%s=%.2f ", RelComp.RN[c[0]], RelComp.ON[c[1]], (double) ok / n)); } System.out.println("CELLS " + sb);
        double[] byRel = new double[6], byOp = new double[3]; int[] nr = new int[6], no = new int[3]; for (RelComp.Inst s : d.iid) { boolean ok = RelComp2.okI(m, s, false); nr[s.rel]++; no[s.op]++; if (ok) { byRel[s.rel]++; byOp[s.op]++; } } StringBuilder sr = new StringBuilder("IID_PAR_RELATION "); for (int i = 0; i < 6; i++) sr.append(String.format("%s=%.3f ", RelComp.RN[i], byRel[i] / nr[i])); sr.append("| IID_PAR_OPERATION "); for (int i = 0; i < 3; i++) sr.append(String.format("%s=%.3f ", RelComp.ON[i], byOp[i] / no[i])); System.out.println(sr);
        long ti = System.nanoTime(); for (int i = 0; i < 1000; i++) { Tape.reset(); m.logits(RelComp.enc(d.iid.get(i % d.iid.size()), 0, false)); } System.out.printf("COUT_INFERENCE_us_par_exemple=%.0f ; mises_a_jour=%d ; secs_entrainement=%.0f%n", (System.nanoTime() - ti) / 1e3 / 1000, steps, trainSecs);
        if (m instanceof Mod) { Mod mm = (Mod) m; System.out.print(transplantReport(mm, p, 300)); System.out.println(probes(mm, p, 1500)); if (m instanceof Two && ((Two) m).v.equals("M5")) { Two t = (Two) m; double[] g = new double[10]; for (int i = 0; i < 300; i++) { Tape.reset(); int[] tk = RelComp.enc(d.iid.get(i), 0, false); Mat gg = Ops.sigmoid(Ops.add(t.gt.lookup(tk), t.gp.lookup(RelComp2.range(10)))); for (int j = 0; j < 10; j++) g[j] += gg.get(j, 0) / 300; } StringBuilder gs = new StringBuilder("PORTES_M5(part du système associatif, positions BOS REL OP x0 x1 x2 y0 y1 y2 MASK) "); for (double x : g) gs.append(String.format("%.2f ", x)); System.out.println(gs); } }
        else System.out.println("INTERVENTIONS non évaluées pour cette architecture (pas d'interface zRelation/zOperation)");
        if (out != null) RelLayout.save(m.ps, out); System.out.printf("TRAIN_DONE secs=%.0f%n", (System.nanoTime() - t0) / 1e9);
    }
    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { RelMemTest.selftest(); return; }
        if (a[0].equals("audit")) { RelMemTest.audit(); return; }
        run(a[0], a[1], Long.parseLong(a[2]), Integer.parseInt(a[3]), Integer.parseInt(a[4]), Integer.parseInt(a[5]), Double.parseDouble(a[6]), a.length > 7 ? a[7] : null);
    }
}
