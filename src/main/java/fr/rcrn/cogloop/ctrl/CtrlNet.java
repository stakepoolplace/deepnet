package fr.rcrn.cogloop.ctrl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.skill.*;

import java.util.*;

/**
 * Controleur recurrent appris.
 * <ul>
 *  <li>Etat recurrent {@code s} (1 x d) : ctrlInit (Mlp, comme RcrnModel) au premier pas, puis ctrlUpdate (Linear 2d -> d).</li>
 *  <li>Memoire de travail : S emplacements (S x d). Lecture par attention (requete = s). Ecriture avec un GATE APPRIS par emplacement
 *      g_k = sigmoid(w . [M_k ; s' ; c]) : M_k' = g_k M_k + (1 - g_k) c (conserver / remplacer). NO_GATE : g_k = 0,5 constant.</li>
 *  <li>Noeuds-taches : propagation de messages sur les relations brutes de l'enonce (somme des predecesseurs, somme des successeurs),
 *      K tours a poids partages, residu + LayerNorm. Aucune propagation n'est « codee » : ce sont des poids appris.</li>
 *  <li>Routage d'operation : {@link SkillActivationNetwork} sur un {@link SkillRegistry} de 7 operations ; seules start/abort/wait
 *      ont une supervision (voir PREREGISTRATION.md §3), les 4 autres sont enregistrees et masquees.</li>
 *  <li>Sorties : logits d'action (WAIT, START(i,m) avec pointeur sur les taches, ABORT(i)) ; logits d'HYPOTHESE « START(i,m) serait accepte ».</li>
 * </ul>
 */
public final class CtrlNet {
    public static final String[] OPS = {"start", "abort", "wait", "read_memory", "propose_hypothesis", "update_context", "terminate"};
    public final int d, hidden, rounds, slots;
    public final Arm arm;
    public final ParamStore ps = new ParamStore();
    final Linear linNode, linCond, linGlobal, linRound, linZ, ctrlUpdate, linCand, linGate, linCtx;
    final Mlp ctrlInit, head;
    final Param ln1g, ln1b, mem0;
    public final SkillRegistry registry;
    final SkillActivationNetwork router;
    private final Mat ones1d;

    public CtrlNet(Arm arm, long seed, int d, int hidden, int rounds, int slots) {
        this.arm = arm; this.d = d; this.hidden = hidden; this.rounds = rounds; this.slots = slots;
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
        registry = new SkillRegistry(ps, d, OPS.length, rnd);
        for (String o : OPS) registry.register(new OpSkill(o));
        router = new SkillActivationNetwork(ps, registry, d, hidden, rnd);
        ones1d = Mat.of(new double[][] {new double[d]});
        Arrays.fill(ones1d.v, 1.0);
    }

    /** Etat recurrent : s (1 x d) et memoire de travail M (slots x d). */
    public static final class Rec { public Mat s, mem; }
    public static final class Out {
        public Mat logits;      // 1 x L (masque applique)
        public Mat hypo;        // n x 2
        public Rec next;
        public Mat gates;       // slots x 1 (ou constante)
        public double[] gateValues() { return gates.v.clone(); }
    }

    private static Mat constRow(double[] a) { Mat m = new Mat(1, a.length); System.arraycopy(a, 0, m.v, 0, a.length); return m; }

    public Out forward(Step st, Rec prev) {
        final int n = st.n;
        Mat xn = new Mat(n, Step.NODE_F);
        for (int i = 0; i < n; i++) System.arraycopy(st.nodes[i], 0, xn.v, i * Step.NODE_F, Step.NODE_F);
        Mat xg = constRow(st.global);
        Mat gIn = Ops.tanh(linGlobal.forward(xg));
        Mat e0 = linNode.forward(xn);                         // n x d
        // vecteur d'objectif : moyenne des noeuds-but (drapeau de but = colonne 4 ; tout a zero dans NO_GOAL)
        double[] gw = new double[n]; double gc = 0;
        for (int i = 0; i < n; i++) { gw[i] = st.nodes[i][4]; gc += gw[i]; }
        if (gc > 0) for (int i = 0; i < n; i++) gw[i] /= gc;
        Mat goalVec = gc > 0 ? Ops.matmul(constRow(gw), Ops.tanh(e0)) : new Mat(1, d);
        Mat s, mem;
        if (prev == null) {
            s = Ops.tanh(ctrlInit.forward(Ops.concatCols(List.of(goalVec, gIn))));
            mem = Ops.add(mem0, new Mat(slots, d));
        } else { s = prev.s; mem = prev.mem; }
        // lecture de la memoire de travail (attention, requete s)
        Mat att = Ops.softmaxRows(Ops.transpose(Ops.matmul(mem, Ops.transpose(s))));   // 1 x S
        Mat read = Ops.matmul(att, mem);                                               // 1 x d
        Mat cond = Ops.tanh(linCond.forward(Ops.concatCols(List.of(s, gIn, goalVec, read))));
        Mat h = Ops.tanh(Ops.addRow(e0, cond));
        Mat apred = adjacency(st.preds, n), asucc = adjacency(st.succs, n);
        for (int k = 0; k < rounds; k++) {
            Mat p = Ops.matmul(apred, h), q = Ops.matmul(asucc, h);
            Mat t = Ops.tanh(linRound.forward(Ops.concatCols(List.of(h, p, q))));
            h = Ops.layerNorm(Ops.add(h, t), ln1g, ln1b);
        }
        Mat pooled = Ops.meanRows(h);
        Mat z = Ops.tanh(linZ.forward(Ops.concatCols(List.of(pooled, gIn, read))));
        Mat s2 = Ops.tanh(ctrlUpdate.forward(Ops.concatCols(List.of(s, z))));
        // ecriture avec gate appris
        Mat cand = Ops.tanh(linCand.forward(z));
        Mat gate;
        if (arm.useGate) {
            Mat gin = Ops.concatCols(List.of(mem, Ops.repeatRows(s2, slots), Ops.repeatRows(cand, slots)));
            gate = Ops.sigmoid(linGate.forward(gin));            // S x 1
        } else {
            gate = new Mat(slots, 1); Arrays.fill(gate.v, 0.5);
        }
        Mat gB = Ops.matmul(gate, ones1d);                       // S x d
        Mat oneMinus = Ops.sub(new Mat(slots, d) { { Arrays.fill(v, 1.0); } }, gB);
        Mat mem2 = Ops.add(Ops.mul(gB, mem), Ops.mul(oneMinus, Ops.repeatRows(cand, slots)));
        // tetes
        Mat ctx = Ops.tanh(linCtx.forward(Ops.concatCols(List.of(s2, gIn, goalVec))));
        Mat zz = head.forward(Ops.concatCols(List.of(h, Ops.repeatRows(ctx, n))));      // n x 5
        Mat start = Ops.reshape(Ops.sliceCols(zz, 0, 2), 1, 2 * n);
        Mat abort = Ops.transpose(Ops.sliceCols(zz, 2, 3));
        Mat hypo = Ops.sliceCols(zz, 3, 5);
        Mat ptr = Ops.concatCols(List.of(new Mat(1, 1), start, abort));                  // 1 x (1+3n)
        Mat opAll = router.logits(s2, goalVec, pooled);                                  // 1 x 7
        Mat op = Ops.sliceCols(opAll, 0, 3);                                             // start, abort, wait
        int L = 1 + 3 * n;
        Mat sel = new Mat(3, L);
        sel.v[2 * L + 0] = 1;
        for (int j = 0; j < 2 * n; j++) sel.v[0 * L + 1 + j] = 1;
        for (int j = 0; j < n; j++) sel.v[1 * L + 1 + 2 * n + j] = 1;
        Mat logits = Ops.add(Ops.add(ptr, Ops.matmul(op, sel)), maskRow(st));
        Out o = new Out();
        o.logits = logits; o.hypo = hypo; o.gates = gate;
        o.next = new Rec(); o.next.s = s2; o.next.mem = mem2;
        return o;
    }

    static Mat maskRow(Step st) {
        Mat m = new Mat(1, st.logits());
        for (int j = 0; j < st.valid.length; j++) if (!st.valid[j]) m.v[j] = -1e4;
        return m;
    }

    static Mat adjacency(int[][] nb, int n) {
        Mat a = new Mat(n, n);
        for (int i = 0; i < n; i++) for (int j : nb[i]) a.v[i * n + j] = 1.0;
        return a;
    }

    /** Perte d'un pas : entropie croisee douce sur les actions + lambda * BCE de l'hypothese (cibles = executeur, entrainement seulement). */
    public Mat stepLoss(Out o, Step st, double lambdaHypo) { return stepLoss(o, st, lambdaHypo, 0); }

    /**
     * MVP 2b : + mu * terme de « non-vraisemblance » -mean(log(1 - p_j)) sur les actions START/ABORT BIEN FORMEES dont la cible est nulle
     * (le solveur ne les veut pas) : penalise la masse de probabilite sur des demarrages/abandons non voulus (piétinement). Entrainement seulement.
     */
    public Mat stepLoss(Out o, Step st, double lambdaHypo, double mu) {
        Mat ce = Ops.softCrossEntropyRows(o.logits, new double[][] {st.target});
        if (mu > 0) {
            int L = st.logits(); double[] mk = new double[L]; int cnt = 0;
            for (int j = 1; j < L; j++) if (st.valid[j] && st.target[j] == 0) { mk[j] = 1; cnt++; }
            if (cnt > 0) {
                Mat p = Ops.softmaxRows(o.logits);
                Mat one = new Mat(1, L); Arrays.fill(one.v, 1.0);
                Mat lq = Ops.logEps(Ops.sub(one, p), 1e-6);
                Mat u = Ops.scale(Ops.sumAll(Ops.mul(lq, constRow(mk))), -1.0 / cnt);
                ce = Ops.add(ce, Ops.scale(u, mu));
            }
        }
        if (lambdaHypo <= 0 || st.ready == null) return ce;
        Mat bce = Ops.bceLogits(Ops.reshape(o.hypo, 1, 2 * st.n), st.ready);
        return Ops.add(ce, Ops.scale(bce, lambdaHypo));
    }
}
