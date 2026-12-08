package fr.rcrn.icl;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * V21 — Rejeu avec distillation (composant générique ; REP-DIST-01). Chaque expérience stockée peut conserver, EN PLUS de son entrée et de son étiquette, les cibles produites par le modèle au moment du stockage :
 * logits (distillation des prédictions antérieures, de type Dark Experience Replay : MSE sur les logits) et état caché final (distillation de représentation intermédiaire). Ces cibles sont des TABLEAUX de nombres
 * copiés au stockage : constantes pendant leur usage (aucun gradient ne traverse l'ancien modèle). Stratégies d'échantillonnage : UNIFORM ; DIVERSE (sélection stratifiée par cellule avant stockage, échantillonnage uniforme) ;
 * PRIORITY (probabilité = ε uniforme + (1−ε) proportionnelle à l'erreur de prédiction courante, ε = 0,5 : une expérience n'est jamais exclue ; les erreurs sont rafraîchies à chaque frontière de tâche, pas à chaque pas).
 * Coûts : stockage en doubles (jetons + étiquette + logits + état), nombre de relectures, passes supplémentaires. Indépendant d'EWC et de MEM-01 (aucune combinaison).
 */
public final class ReplayDistill {
    public enum Strat { UNIFORM, DIVERSE, PRIORITY }
    public static final class Item { public RelComp2.Ex ex; public double[] logits, hidden; public double err = 1.0; public String task; public int cell; }
    /** Réseau plat 3 couches exposant l'état caché final (même famille que le plat de REP-01). */
    public static final class DNet extends RelComp2.M {
        final RelMem.Enc enc; final Linear head; final int d;
        public DNet(int d, int layers, int dff, long seed) { Random r = new Random(seed); ps = new ParamStore(); this.d = d; enc = new RelMem.Enc(ps, "h", d, dff, layers, r); head = new Linear(ps, "hd", d, Rel.VOCAB, r); }
        public Mat hidden(int[] tok) { Mat x = enc.fwd(tok, null, null); return Ops.sliceRows(x, x.r - 1, x.r); }
        Mat logits(int[] tok) { return head.forward(hidden(tok)); }
    }
    public final List<Item> items = new ArrayList<>(); public final Strat strat; public final double eps; public long replayed = 0; private double[] cum;
    public ReplayDistill(Strat s, double eps) { strat = s; this.eps = eps; }
    /** Stocke perTask expériences d'une tâche à partir d'un pool de candidats ; fige logits/état si demandé. */
    public void addTask(String task, List<RelComp2.Ex> pool, int perTask, DNet m, boolean keepLogits, boolean keepHidden) {
        List<RelComp2.Ex> sel = new ArrayList<>();
        if (strat == Strat.DIVERSE) { Map<Integer, Deque<RelComp2.Ex>> by = new TreeMap<>(); for (RelComp2.Ex e : pool) by.computeIfAbsent(cellOf(e), k -> new ArrayDeque<>()).add(e); boolean any = true; while (sel.size() < perTask && any) { any = false; for (Deque<RelComp2.Ex> q : by.values()) if (!q.isEmpty() && sel.size() < perTask) { sel.add(q.poll()); any = true; } } }
        else sel.addAll(pool.subList(0, Math.min(perTask, pool.size())));
        for (RelComp2.Ex e : sel) { Item it = new Item(); it.ex = e; it.task = task; it.cell = cellOf(e);
            if (keepLogits || keepHidden) { Tape.reset(); Mat h = m.hidden(e.tok); Mat l = m.head.forward(h); if (keepLogits) it.logits = l.copyOfRow(0); if (keepHidden) it.hidden = h.copyOfRow(0); }
            items.add(it); }
        cum = null; }
    static int cellOf(RelComp2.Ex e) { RelComp.Inst q = RelComp.dec(e.tok, 0); return q.rel * 3 + q.op; }
    /** Rafraîchit l'erreur de prédiction (1 − p(étiquette)) de chaque expérience stockée avec le modèle courant. Coût : une passe avant par expérience. */
    public void refreshErrors(DNet m) { for (Item it : items) { Tape.reset(); Mat l = m.logits(it.ex.tok); double mx = -1e300; for (int c : it.ex.cands) mx = Math.max(mx, l.get(0, c)); double z = 0, pt = 0; for (int c : it.ex.cands) { double e = Math.exp(l.get(0, c) - mx); z += e; if (c == it.ex.target) pt = e; } it.err = 1.0 - pt / z; } cum = null; }
    double[] probs() { int n = items.size(); double[] p = new double[n]; if (strat != Strat.PRIORITY) { Arrays.fill(p, 1.0 / n); return p; } double s = 0; for (Item it : items) s += it.err + 0.05; for (int i = 0; i < n; i++) p[i] = eps / n + (1 - eps) * (items.get(i).err + 0.05) / s; return p; }
    public Item sample(Random r) { if (cum == null) { double[] p = probs(); cum = new double[p.length]; double a = 0; for (int i = 0; i < p.length; i++) { a += p[i]; cum[i] = a; } } double u = r.nextDouble() * cum[cum.length - 1]; int lo = 0, hi = cum.length - 1; while (lo < hi) { int mid = (lo + hi) >>> 1; if (cum[mid] < u) lo = mid + 1; else hi = mid; } replayed++; return items.get(lo); }
    public double[] probabilities() { return probs(); }
    public boolean isEmpty() { return items.isEmpty(); }
    public long storedDoubles() { long n = 0; for (Item it : items) n += it.ex.tok.length + 1 + (it.logits == null ? 0 : it.logits.length) + (it.hidden == null ? 0 : it.hidden.length); return n; }
    public int cellsCovered() { Set<Integer> s = new HashSet<>(); for (Item it : items) s.add(it.cell); return s.size(); }
    /** Perte d'un élément rejoué : CE sur l'étiquette (poids ce) + α·MSE logits (si logitsW>0 et logits stockés) + β·MSE état (si hiddenW>0). Les cibles sont constantes. */
    public static Mat loss(DNet m, Item it, double ceW, double logitsW, double hiddenW) {
        Mat h = m.hidden(it.ex.tok); Mat l = m.head.forward(h); Mat total = null;
        if (ceW > 0) total = Ops.scale(Ops.crossEntropyRows(l, new int[] { it.ex.target }), ceW);
        if (logitsW > 0 && it.logits != null) { Mat d = Ops.scale(Ops.mse(l, Mat.of(new double[][] { it.logits })), logitsW); total = total == null ? d : Ops.add(total, d); }
        if (hiddenW > 0 && it.hidden != null) { Mat d = Ops.scale(Ops.mse(h, Mat.of(new double[][] { it.hidden })), hiddenW); total = total == null ? d : Ops.add(total, d); }
        return total; }
}
