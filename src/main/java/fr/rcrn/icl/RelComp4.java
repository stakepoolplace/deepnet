package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.io.*;
import java.util.*;

/**
 * V20 — COMP3b : CNet v3 (regroupement ITÉRATIF, de type tableau latent). Motif (COMP3) : en une passe de pooling, les unités v2 (cn2L4) apprennent plus lentement que le plat, qui conserve un flux par jeton pendant toute la profondeur.
 * CNet v3 : un flux de jetons (encodeur 1 couche) et K unités conceptuelles + 1 unité-réponse ; R rondes de [unités ← jetons (cross-attention multi-têtes) ; auto-attention des unités + FF] ; en option (mode B) les jetons relisent les unités
 * (cross-attention jetons ← unités : influence descendante) avant la ronde suivante. Les unités sont initialisées par des vecteurs appris indépendants du contenu (aucune frontière sémantique fournie). Les calculs entre jetons (comparaison de valeurs) peuvent
 * se poursuivre pendant R rondes au lieu d'être achevés avant un goulot de pooling. Réutilise RelComp3.run (même entraînement/échelle de budget).
 */
public final class RelComp4 {
    static class CNet3 extends RelComp2.M {
        final int d, K, R; final boolean back; final Embedding tok, pos; final Param lat0, ans0; final ContextualAttention enc; final LayerNormLayer encL1, encL2; final Mlp encFf;
        final ContextualAttention[] xa, sa, ta; final LayerNormLayer[] l1, l2, l3, lt; final Mlp[] ff, tff; final LayerNormLayer lnf; final Linear head;
        CNet3(int d, int K, int R, int dff, boolean back, long seed) {
            Random rnd = new Random(seed); ps = new ParamStore(); this.d = d; this.K = K; this.R = R; this.back = back; tok = new Embedding(ps, "c.tok", Rel.VOCAB, d, rnd); pos = new Embedding(ps, "c.pos", 16, d, rnd);
            lat0 = ps.add(Param.normal("c.lat0", K, d, 0.5, rnd)); ans0 = ps.add(Param.normal("c.ans0", 1, d, 0.3, rnd));
            enc = new ContextualAttention(ps, "c.enc", d, 4, 0, false, false, rnd); encL1 = new LayerNormLayer(ps, "c.encl1", d); encL2 = new LayerNormLayer(ps, "c.encl2", d); encFf = new Mlp(ps, "c.encff", d, dff, d, rnd);
            xa = new ContextualAttention[R]; sa = new ContextualAttention[R]; ta = new ContextualAttention[R]; l1 = new LayerNormLayer[R]; l2 = new LayerNormLayer[R]; l3 = new LayerNormLayer[R]; lt = new LayerNormLayer[R]; ff = new Mlp[R]; tff = new Mlp[R];
            for (int r = 0; r < R; r++) { xa[r] = new ContextualAttention(ps, "c.xa" + r, d, 4, 0, false, false, rnd); sa[r] = new ContextualAttention(ps, "c.sa" + r, d, 4, 0, false, false, rnd); l1[r] = new LayerNormLayer(ps, "c.l1_" + r, d); l2[r] = new LayerNormLayer(ps, "c.l2_" + r, d); l3[r] = new LayerNormLayer(ps, "c.l3_" + r, d); ff[r] = new Mlp(ps, "c.ff" + r, d, dff, d, rnd);
                if (back && r < R - 1) { ta[r] = new ContextualAttention(ps, "c.ta" + r, d, 4, 0, false, false, rnd); lt[r] = new LayerNormLayer(ps, "c.lt" + r, d); tff[r] = new Mlp(ps, "c.tff" + r, d, dff, d, rnd); } }
            lnf = new LayerNormLayer(ps, "c.lnf", d); head = new Linear(ps, "c.head", d, Rel.VOCAB, rnd);
        }
        Mat logits(int[] tokens) {
            int t = tokens.length; Mat x = Ops.add(tok.lookup(tokens), pos.lookup(RelComp2.range(t))); double[][] zt = new double[t][t]; Mat h = encL1.forward(x); x = Ops.add(x, enc.forward(h, h, null, null, null, null, zt).out); x = Ops.add(x, encFf.forward(encL2.forward(x)));
            Mat u = Ops.concatRows(Arrays.asList(lat0, ans0)); int n = K + 1; double[][] zu = new double[n][n];
            for (int r = 0; r < R; r++) {
                Mat hu = l1[r].forward(u), hx = l2[r].forward(x); u = Ops.add(u, xa[r].forward(hu, hx, null, null, null, null, null).out);                 // unités ← jetons
                Mat h2 = l3[r].forward(u); u = Ops.add(u, sa[r].forward(h2, h2, null, null, null, null, zu).out); u = Ops.add(u, ff[r].forward(l1[r].forward(u)));
                if (back && r < R - 1) { Mat hx2 = lt[r].forward(x), hu2 = l3[r].forward(u); x = Ops.add(x, ta[r].forward(hx2, hu2, null, null, null, null, null).out); x = Ops.add(x, tff[r].forward(l2[r].forward(x))); }   // jetons ← unités
            }
            return head.forward(lnf.forward(Ops.sliceRows(u, K, K + 1)));
        }
    }
    static RelComp2.M model(String arch, long seed) {
        long s = seed * 7919 + 13;
        switch (arch) {
            case "cn3L4": return new CNet3(64, 4, 2, 128, false, s);
            case "cn3L4r3": return new CNet3(64, 4, 3, 128, false, s);
            case "cn3L8": return new CNet3(64, 8, 2, 128, false, s);
            case "cn3B4": return new CNet3(64, 4, 2, 128, true, s);
            default: return RelComp3.model3(arch, seed);
        }
    }
    static void selftest() {
        int fails = 0; Random r = new Random(3);
        for (String a : new String[] { "cn3L4", "cn3L4r3", "cn3L8", "cn3B4" }) { RelComp2.M m = model(a, 1); RelComp.Inst s = RelComp.gen(r, 1, 2); int[] t = RelComp.enc(s, 0, false); Tape.reset(); Mat l = m.logits(t); boolean ok = l.r == 1 && l.c == Rel.VOCAB; m.ps.zeroGrad(); Tape.reset(); Tape.backward(Ops.crossEntropyRows(m.logits(t), new int[] { Rel.OK })); ok &= m.ps.gradNorm() > 0; fails += RelComp2.rep(a + " : sortie 1×V, gradient non nul, params=" + m.params(), ok); }
        // sensibilité : changer un jeton d'entrée change la sortie (pas de chemin mort)
        { RelComp2.M m = model("cn3L4", 2); RelComp.Inst s = RelComp.gen(r, 0, 0); int[] a = RelComp.enc(s, 0, false); int[] b = a.clone(); b[4] = Rel.val(1, (b[4] - Rel.val(1, 0) + 3) % 10); Tape.reset(); Mat la = m.logits(a); double x = la.get(0, Rel.OK); Tape.reset(); double y = m.logits(b).get(0, Rel.OK); fails += RelComp2.rep("cn3L4 : la sortie dépend des jetons d'entrée (écart " + String.format("%.4f", Math.abs(x - y)) + ")", Math.abs(x - y) > 1e-6); }
        System.out.println(fails == 0 ? "SELFTEST_OK" : "SELFTEST_ECHEC " + fails);
    }
    public static void main(String[] a) throws Exception {
        if (a[0].equals("selftest")) { selftest(); return; }
        RelComp3.modelHook = RelComp4::model; RelComp3.main(a);
    }
}
