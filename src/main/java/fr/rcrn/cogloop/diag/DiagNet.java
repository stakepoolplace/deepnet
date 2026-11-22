package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.ctrl.Step;
import fr.rcrn.math.Operation;
import fr.rcrn.math.TypedValue;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.skill.*;

import java.util.*;

/**
 * Reimplementation INSTRUMENTEE de {@link CtrlNet} (aucune classe existante n'est modifiee). En mode {@link Variant#FAITHFUL} elle cree les
 * parametres dans le MEME ordre que CtrlNet (memes graines => memes poids initiaux ; poids d'un CtrlNet restaurables via {@link #fromCtrl}) et
 * calcule les memes logits (teste). Les variantes (D5) ajoutent des parametres APRES ceux de CtrlNet.
 * Sondes : saturation tanh/LayerNorm, representations finales des taches.
 */
public final class DiagNet {
    /** Variantes d'architecture (une seule a la fois en D5). */
    public enum Variant {
        FAITHFUL(false, false, false), NO_MEM(true, false, false), REINJECT(false, true, false), HIER(false, false, true), NO_MEM_REINJECT(true, true, false), NO_MEM_HIER(true, false, true);
        public final boolean noMem, reinject, hier;
        Variant(boolean n, boolean r, boolean h) { noMem = n; reinject = r; hier = h; }
    }

    public final int d, hidden, rounds, slots;
    public final Arm arm;
    public final Variant variant;
    public final ParamStore ps = new ParamStore();
    private final Linear linNode, linCond, linGlobal, linRound, linZ, ctrlUpdate, linCand, linGate, linCtx, linRound4;
    private final Mlp ctrlInit, head;
    private final Param ln1g, ln1b, mem0;
    private final SkillRegistry registry;
    private final SkillActivationNetwork router;
    private final Mat ones1d;

    private record Op(String id) implements CognitiveSkill {
        @Override public boolean supports(Operation op) { return false; }
        @Override public SkillResult execute(Operation op, TypedValue a, TypedValue b) { throw new UnsupportedOperationException(id); }
    }

    public DiagNet(Arm arm, long seed, int d, int hidden, int rounds, int slots, Variant variant) {
        this.arm = arm; this.d = d; this.hidden = hidden; this.rounds = rounds; this.slots = slots; this.variant = variant;
        Random rnd = new Random(seed);
        linNode = new Linear(ps, "node", Step.NODE_F, d, rnd);
        linGlobal = new Linear(ps, "global", Step.GLOBAL_F, d, rnd);
        linCond = new Linear(ps, "cond", 4 * d, d, rnd);
        linRound = new Linear(ps, "round", 3 * d, d, rnd);
        ln1g = ps.add(Param.constant("ln.g", 1, d, 1.0)); ln1b = ps.add(Param.constant("ln.b", 1, d, 0.0));
        linZ = new Linear(ps, "z", 3 * d, d, rnd);
        ctrlInit = new Mlp(ps, "ctrl.init", 2 * d, hidden, d, rnd);
        ctrlUpdate = new Linear(ps, "ctrl.update", 2 * d, d, rnd);
        linCand = new Linear(ps, "cand", d, d, rnd);
        linGate = arm.useGate ? new Linear(ps, "gate", 3 * d, 1, rnd) : null;
        mem0 = ps.add(Param.normal("mem0", slots, d, 0.3, rnd));
        linCtx = new Linear(ps, "ctx", 3 * d, d, rnd);
        head = new Mlp(ps, "head", 2 * d, hidden, 5, rnd);
        registry = new SkillRegistry(ps, d, CtrlNet.OPS.length, rnd);
        for (String o : CtrlNet.OPS) registry.register(new Op(o));
        router = new SkillActivationNetwork(ps, registry, d, hidden, rnd);
        // parametres supplementaires des variantes : APRES ceux de CtrlNet
        linRound4 = variant.reinject ? new Linear(ps, "round4", 4 * d, d, new Random(seed + 99)) : null;
        ones1d = Mat.of(new double[][] {new double[d]});
        Arrays.fill(ones1d.v, 1.0);
    }

    /** Copie fidele des poids d'un CtrlNet (meme configuration) dans une DiagNet FAITHFUL. */
    public static DiagNet fromCtrl(CtrlNet c) {
        DiagNet n = new DiagNet(c.arm, 1L, c.d, c.hidden, c.rounds, c.slots, Variant.FAITHFUL);
        n.ps.restore(c.ps.snapshot());
        return n;
    }

    public static final class Rec { public Mat s, mem; }
    /** Sorties + sondes. */
    public static final class Out {
        public Mat logits, hypo; public Rec next; public Mat gates;
        public Mat hFinal;                        // n x d : representation finale des taches
        public double[] hypoLogits;               // 2n (aplati : 2i+m)
        public int tanhCount, tanhSat, lnCount, lnSat;   // saturation (|tanh|>0,95 ; |LayerNorm|>2)
        public double tanhSatRate() { return tanhCount == 0 ? 0 : (double) tanhSat / tanhCount; }
        public double lnSatRate() { return lnCount == 0 ? 0 : (double) lnSat / lnCount; }
    }

    private static Mat constRow(double[] a) { Mat m = new Mat(1, a.length); System.arraycopy(a, 0, m.v, 0, a.length); return m; }
    private static Mat adjacency(int[][] nb, int n) { Mat a = new Mat(n, n); for (int i = 0; i < n; i++) for (int j : nb[i]) a.v[i * n + j] = 1.0; return a; }
    private static Mat maskRow(Step st) { Mat m = new Mat(1, st.logits()); for (int j = 0; j < st.valid.length; j++) if (!st.valid[j]) m.v[j] = -1e4; return m; }
    private static void sat(Out o, Mat t, double thr, boolean ln) {
        for (double x : t.v) {
            if (ln) { o.lnCount++; if (Math.abs(x) > thr) o.lnSat++; } else { o.tanhCount++; if (Math.abs(x) > thr) o.tanhSat++; }
        }
    }

    public Out forward(Step st, Rec prev) {
        final int n = st.n;
        Out o = new Out();
        Mat xn = new Mat(n, Step.NODE_F);
        for (int i = 0; i < n; i++) System.arraycopy(st.nodes[i], 0, xn.v, i * Step.NODE_F, Step.NODE_F);
        Mat xg = constRow(st.global);
        Mat gIn = Ops.tanh(linGlobal.forward(xg));
        Mat e0 = linNode.forward(xn);
        double[] gw = new double[n]; double gc = 0;
        for (int i = 0; i < n; i++) { gw[i] = st.nodes[i][4]; gc += gw[i]; }
        if (gc > 0) for (int i = 0; i < n; i++) gw[i] /= gc;
        Mat goalVec = gc > 0 ? Ops.matmul(constRow(gw), Ops.tanh(e0)) : new Mat(1, d);
        Mat s, mem;
        if (prev == null || variant.noMem) {
            // NO_MEM : aucun etat recurrent entre decisions ; le contexte est recalcule a chaque pas depuis le but et le global
            s = Ops.tanh(ctrlInit.forward(Ops.concatCols(List.of(goalVec, gIn))));
            mem = Ops.add(mem0, new Mat(slots, d));
        } else { s = prev.s; mem = prev.mem; }
        Mat read;
        if (variant.noMem) read = new Mat(1, d);
        else {
            Mat att = Ops.softmaxRows(Ops.transpose(Ops.matmul(mem, Ops.transpose(s))));
            read = Ops.matmul(att, mem);
        }
        Mat cond = Ops.tanh(linCond.forward(Ops.concatCols(List.of(s, gIn, goalVec, read))));
        Mat h = Ops.tanh(Ops.addRow(e0, cond));
        Mat apred = adjacency(st.preds, n), asucc = adjacency(st.succs, n);
        for (int k = 0; k < rounds; k++) {
            Mat p = Ops.matmul(apred, h), q = Ops.matmul(asucc, h);
            Mat t = variant.reinject ? Ops.tanh(linRound4.forward(Ops.concatCols(List.of(h, p, q, e0)))) : Ops.tanh(linRound.forward(Ops.concatCols(List.of(h, p, q))));
            sat(o, t, 0.95, false);
            h = Ops.layerNorm(Ops.add(h, t), ln1g, ln1b);
            sat(o, h, 2.0, true);
        }
        o.hFinal = h;
        Mat pooled = Ops.meanRows(h);
        Mat z = Ops.tanh(linZ.forward(Ops.concatCols(List.of(pooled, gIn, read))));
        Mat s2 = Ops.tanh(ctrlUpdate.forward(Ops.concatCols(List.of(s, z))));
        Mat cand = Ops.tanh(linCand.forward(z));
        Mat gate;
        if (arm.useGate) gate = Ops.sigmoid(linGate.forward(Ops.concatCols(List.of(mem, Ops.repeatRows(s2, slots), Ops.repeatRows(cand, slots)))));
        else { gate = new Mat(slots, 1); Arrays.fill(gate.v, 0.5); }
        Mat gB = Ops.matmul(gate, ones1d);
        Mat oneMinus = Ops.sub(new Mat(slots, d) { { Arrays.fill(v, 1.0); } }, gB);
        Mat mem2 = Ops.add(Ops.mul(gB, mem), Ops.mul(oneMinus, Ops.repeatRows(cand, slots)));
        Mat ctx = Ops.tanh(linCtx.forward(Ops.concatCols(List.of(s2, gIn, goalVec))));
        Mat zz = head.forward(Ops.concatCols(List.of(h, Ops.repeatRows(ctx, n))));
        Mat start = Ops.reshape(Ops.sliceCols(zz, 0, 2), 1, 2 * n);
        Mat abort = Ops.transpose(Ops.sliceCols(zz, 2, 3));
        Mat hypo = Ops.sliceCols(zz, 3, 5);
        Mat ptr = Ops.concatCols(List.of(new Mat(1, 1), start, abort));
        Mat opAll = router.logits(s2, goalVec, pooled);
        Mat op = Ops.sliceCols(opAll, 0, 3);
        int L = 1 + 3 * n;
        Mat logits;
        if (!variant.hier) {
            Mat sel;
            sel = new Mat(3, L);
            sel.v[2 * L + 0] = 1;
            for (int j = 0; j < 2 * n; j++) sel.v[0 * L + 1 + j] = 1;
            for (int j = 0; j < n; j++) sel.v[1 * L + 1 + 2 * n + j] = 1;
            logits = Ops.add(Ops.add(ptr, Ops.matmul(op, sel)), maskRow(st));
        } else {
            // P(operation) * P(tache,mode | operation) : logits = log P(op) + log P(. | op), masques par famille
            double[] opMask = new double[3];
            boolean anyStart = false, anyAbort = false;
            for (int j = 1; j < 1 + 2 * n; j++) anyStart |= st.valid[j];
            for (int j = 1 + 2 * n; j < L; j++) anyAbort |= st.valid[j];
            opMask[0] = anyStart ? 0 : -1e4; opMask[1] = anyAbort ? 0 : -1e4; opMask[2] = st.valid[0] ? 0 : -1e4;
            Mat lop = Ops.logEps(Ops.softmaxRows(Ops.add(op, constRow(opMask))), 1e-12);      // 1 x 3 (start, abort, wait)
            Mat mk = maskRow(st);
            Mat pS = Ops.logEps(Ops.softmaxRows(Ops.add(Ops.sliceCols(ptr, 1, 1 + 2 * n), Ops.sliceCols(mk, 1, 1 + 2 * n))), 1e-12);
            Mat pA = Ops.logEps(Ops.softmaxRows(Ops.add(Ops.sliceCols(ptr, 1 + 2 * n, L), Ops.sliceCols(mk, 1 + 2 * n, L))), 1e-12);
            Mat sel = new Mat(3, L);
            sel.v[2 * L + 0] = 1;
            for (int j = 0; j < 2 * n; j++) sel.v[0 * L + 1 + j] = 1;
            for (int j = 0; j < n; j++) sel.v[1 * L + 1 + 2 * n + j] = 1;
            Mat within = Ops.concatCols(List.of(new Mat(1, 1), pS, pA));
            logits = Ops.add(Ops.add(within, Ops.matmul(lop, sel)), mk);
        }
        o.logits = logits; o.hypo = hypo; o.gates = gate;
        o.hypoLogits = hypo.v.clone();
        o.next = new Rec(); o.next.s = s2; o.next.mem = mem2;
        return o;
    }
}
