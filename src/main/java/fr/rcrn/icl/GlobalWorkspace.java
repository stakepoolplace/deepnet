package fr.rcrn.icl;

import fr.rcrn.attention.ContextualAttention;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — Global Latent Workspace (composant générique, STUDY_V21_GW_ABS_DIST.md). Espace de travail partagé, TEMPORAIRE et de CAPACITÉ LIMITÉE (nSlots × d), indépendant de toute tâche.
 * Chaque système garde ses paramètres : il PROPOSE des lignes (Proposer, paramètres propres) ; le workspace les met en COMPÉTITION pour l'écriture (attention où les créneaux interrogent les propositions ;
 * softmax sur les propositions = compétition, option top-k dur) ; l'état est PERSISTANT d'un cycle à l'autre (résiduel) ; chaque système LIT/diffuse (Reader, paramètres propres, résiduel).
 * Aucun ordre d'intervention des modules n'est fixé : tous proposent à chaque cycle ; un routeur appris (option) module la contribution de chaque système selon l'état courant du workspace.
 * Modes d'écriture : COMPETITIVE (softmax, option top-k), ACCUMULATE (sans compétition : moyenne des propositions → créneaux par projection, contrôle).
 * Interventions : ablation d'un système, remplacement de ses propositions (donneur), réinitialisation à chaque cycle, nombre de cycles variable. Aucun mécanisme n'est présenté comme validant une hypothèse cognitive.
 */
public final class GlobalWorkspace {
    public enum Write { COMPETITIVE, ACCUMULATE }
    public final int d, nSlots, nSpec, topk; public final Write mode; public final boolean router;
    final Param slot0; final LayerNormLayer lnM, lnP, lnF; final ContextualAttention wr; final Mlp ff; final Linear acc, route;
    final Reader[] readers; final Proposer[] proposers;

    /** Intervention de recherche : ablation / donneur / remise à zéro. */
    public static final class Iv {
        public boolean[] ablate; public boolean resetEachCycle; public int cycles = -1;
        public Mat[][] donor;            // donor[cycle][système] = propositions à utiliser à la place (cycle, système) ; null = aucune
        public int donorCycle = -1;      // cycle (≥0) où le remplacement s'applique ; -1 = tous
        public boolean freezeWorkspace;  // lecture seule d'un workspace vide (ablation globale)
    }
    /** Trace : propositions et portes par cycle/système, états du workspace. */
    public static final class Trace { public final List<Mat[]> props = new ArrayList<>(); public final List<double[]> gates = new ArrayList<>(); public final List<Mat> states = new ArrayList<>(); public final List<double[]> keptMass = new ArrayList<>(); }

    public GlobalWorkspace(ParamStore ps, String n, int d, int nSlots, int nSpec, int nProp, int topk, Write mode, boolean router, int dff, Random r) {
        this.d = d; this.nSlots = nSlots; this.nSpec = nSpec; this.topk = topk; this.mode = mode; this.router = router;
        slot0 = ps.add(Param.normal(n + ".slot0", nSlots, d, 0.5, r)); lnM = new LayerNormLayer(ps, n + ".lnM", d); lnP = new LayerNormLayer(ps, n + ".lnP", d); lnF = new LayerNormLayer(ps, n + ".lnF", d);
        wr = new ContextualAttention(ps, n + ".wr", d, 4, 0, false, false, r); ff = new Mlp(ps, n + ".ff", d, dff, d, r);
        acc = mode == Write.ACCUMULATE ? new Linear(ps, n + ".acc", d, nSlots * d, r) : null; route = router ? new Linear(ps, n + ".route", nSlots * d, nSpec, r) : null;
        readers = new Reader[nSpec]; proposers = new Proposer[nSpec]; for (int k = 0; k < nSpec; k++) { readers[k] = new Reader(ps, n + ".rd" + k, d, dff, r); proposers[k] = new Proposer(ps, n + ".pr" + k, nProp, d, dff, r); }
    }
    /** Lecture/diffusion par un système (paramètres propres) : h ← h + attn(h, M), puis FF. */
    public static final class Reader { final LayerNormLayer l1, l2, l3; final ContextualAttention at; final Mlp ff;
        Reader(ParamStore ps, String n, int d, int dff, Random r) { l1 = new LayerNormLayer(ps, n + ".l1", d); l2 = new LayerNormLayer(ps, n + ".l2", d); l3 = new LayerNormLayer(ps, n + ".l3", d); at = new ContextualAttention(ps, n + ".at", d, 4, 0, false, false, r); ff = new Mlp(ps, n + ".ff", d, dff, d, r); }
        Mat fwd(Mat h, Mat M) { h = Ops.add(h, at.forward(l1.forward(h), l2.forward(M), null, null, null, null, null).out); return Ops.add(h, ff.forward(l3.forward(h))); } }
    /** Proposition d'un système : nProp lignes obtenues par requêtes apprises sur ses propres états. */
    public static final class Proposer { final Param q; final LayerNormLayer lq, lx; final ContextualAttention at; final Mlp ff; final LayerNormLayer lo;
        Proposer(ParamStore ps, String n, int nProp, int d, int dff, Random r) { q = ps.add(Param.normal(n + ".q", nProp, d, 0.5, r)); lq = new LayerNormLayer(ps, n + ".lq", d); lx = new LayerNormLayer(ps, n + ".lx", d); lo = new LayerNormLayer(ps, n + ".lo", d); at = new ContextualAttention(ps, n + ".at", d, 4, 0, false, false, r); ff = new Mlp(ps, n + ".ff", d, dff, d, r); }
        Mat fwd(Mat x) { Mat o = Ops.add(q, at.forward(lq.forward(q), lx.forward(x), null, null, null, null, null).out); return Ops.add(o, ff.forward(lo.forward(o))); } }

    public Mat init() { return slot0; }

    /** Écriture : propositions de tous les systèmes (déjà éventuellement ablatées/remplacées) → nouvel état. gates : contribution par système (routeur) ou null. */
    public Mat write(Mat M, Mat[] props, double[] keep, Trace tr) {
        List<Mat> scaled = new ArrayList<>(); for (int k = 0; k < props.length; k++) scaled.add(props[k]);
        Mat P = Ops.concatRows(scaled); int nP = P.r; Mat Mn;
        if (mode == Write.COMPETITIVE) {
            double[][] add = new double[nSlots][nP];
            if (topk > 0 && topk < nP) {   // sélection dure : les topk propositions de plus grand score moyen (détaché) ; les autres ne peuvent pas écrire
                double[] sc = new double[nP]; for (int j = 0; j < nP; j++) { double s = 0; for (int i = 0; i < nSlots; i++) for (int c = 0; c < d; c++) s += M.get(i, c) * P.get(j, c); sc[j] = s / nSlots; }
                Integer[] ord = new Integer[nP]; for (int j = 0; j < nP; j++) ord[j] = j; Arrays.sort(ord, (a, b) -> Double.compare(sc[b], sc[a])); boolean[] ok = new boolean[nP]; for (int j = 0; j < topk; j++) ok[ord[j]] = true;
                for (int i = 0; i < nSlots; i++) for (int j = 0; j < nP; j++) if (!ok[j]) add[i][j] = -1e9;
                if (tr != null) { double[] km = new double[nP]; for (int j = 0; j < nP; j++) km[j] = ok[j] ? 1 : 0; tr.keptMass.add(km); } }
            Mn = Ops.add(M, wr.forward(lnM.forward(M), lnP.forward(P), null, null, null, null, add).out);
        } else {
            Mat mean = Ops.meanRows(P); Mat up = Ops.reshape(acc.forward(lnP.forward(mean)), nSlots, d); Mn = Ops.add(M, up);
        }
        return Ops.add(Mn, ff.forward(lnF.forward(Mn)));
    }
    /** Routeur appris : porte sigmoïde par système, fonction de l'état courant du workspace (aucun ordre fixé). */
    public double[] gatesOf(Mat M, Mat[] outGate) {
        if (!router) return null; Mat g = Ops.sigmoid(route.forward(Ops.reshape(M, 1, nSlots * d))); outGate[0] = g; double[] a = new double[nSpec]; for (int k = 0; k < nSpec; k++) a[k] = g.get(0, k); return a; }

    /** Applique routeur / ablation / donneur aux propositions d'un cycle. */
    public Mat[] shape(Mat M, Mat[] props, int cycle, Iv iv, Trace tr) {
        Mat[] out = new Mat[props.length]; Mat[] gm = new Mat[1]; double[] g = gatesOf(M, gm);
        for (int k = 0; k < props.length; k++) {
            Mat p = props[k];
            if (iv != null && iv.donor != null && cycle < iv.donor.length && iv.donor[cycle] != null && iv.donor[cycle][k] != null && (iv.donorCycle < 0 || iv.donorCycle == cycle)) p = iv.donor[cycle][k];
            if (g != null) p = Ops.mul(p, broadcast(Ops.sliceCols(gm[0], k, k + 1), p.r, p.c));
            if (iv != null && iv.ablate != null && iv.ablate[k]) p = Ops.scale(p, 0.0);
            out[k] = p; }
        if (tr != null) { tr.props.add(props); tr.gates.add(g); }
        return out;
    }
    static Mat broadcast(Mat col1x1, int r, int c) { Mat ones = Mat.of(onesArr(1, c)); return Ops.repeatRows(Ops.matmul(col1x1, ones), r); }
    static double[][] onesArr(int r, int c) { double[][] a = new double[r][c]; for (double[] x : a) Arrays.fill(x, 1.0); return a; }

    /** Boucle de cycles génériques : états des systèmes (une matrice par système), mise à jour des systèmes entre les cycles via `step` (fourni par l'appelant, paramètres propres). */
    public interface Step { Mat fwd(int k, int cycle, Mat state, Mat Mread); }
    public Mat run(Mat[] states, int cycles, Step step, Iv iv, Trace tr) {
        Mat M = init(); int C = iv != null && iv.cycles >= 0 ? iv.cycles : cycles;
        for (int c = 0; c < C; c++) {
            if (iv != null && iv.resetEachCycle) M = init();
            Mat[] props = new Mat[nSpec]; for (int k = 0; k < nSpec; k++) props[k] = proposers[k].fwd(states[k]);
            Mat[] shaped = shape(M, props, c, iv, tr); M = write(M, shaped, null, tr); if (tr != null) tr.states.add(M);
            Mat Mread = iv != null && iv.freezeWorkspace ? Ops.scale(M, 0.0) : M;
            for (int k = 0; k < nSpec; k++) { states[k] = readers[k].fwd(states[k], Mread); if (step != null) states[k] = step.fwd(k, c, states[k], Mread); }
        }
        return M;
    }
}
