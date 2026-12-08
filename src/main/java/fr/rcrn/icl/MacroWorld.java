package fr.rcrn.icl;

import java.util.*;

/**
 * V20 ICL-01a : monde macro (instrument, indépendant de cogd). Les formes sont des jetons anonymes tirés dans un pool ; leurs RÔLES (saisissable, porteur, cible, déclencheur) et le MÉCANISME d'allumage
 * (porter-puis-déposer, toucher, toucher-en-séquence, saisir-sur-la-cible) sont tirés par instance et ne sont jamais fournis au modèle. Une macro REACH(forme) est FOURNIE : elle amène la main sur l'entité de cette forme
 * (capacité spatiale encapsulée, non attribuée au modèle). Les événements observés sont génériques (main sur forme, saisie, allumage, dépôt, rien).
 * Familles : F1 porter-déposer ; F2 toucher ; F3 toucher x puis y ; F4 SAISIR sur la cible (tenue à part de l'entraînement) ; F12 composition : une cible par porter, une par toucher, but = les deux allumées (tenue à part).
 */
public final class MacroWorld {
    public static final int POOL = 24, NSH = 6, H = 6;
    public static final int CARRY = 0, TOUCH = 1, SEQ = 2, GRIPLIGHT = 3;
    public static final int F1 = 0, F2 = 1, F3 = 2, F4 = 3, F12 = 4;
    public final int family;
    public final int[] shapes = new int[NSH];
    public final boolean[] grippable = new boolean[POOL], carrier = new boolean[POOL];
    public final int[] mech = new int[POOL];
    public int trigger = -1, need = 1;
    // layout et état
    public int[] layout;
    int handOn = -1, grip = -1, last = -1, nlit = 0;
    boolean[] lit = new boolean[POOL];
    public int steps = 0;

    private MacroWorld(int family) { this.family = family; Arrays.fill(mech, -1); }

    public static MacroWorld sample(int family, Random r) {
        List<Integer> pool = new ArrayList<>(); for (int i = 0; i < POOL; i++) pool.add(i); Collections.shuffle(pool, r);
        int[] sh = new int[NSH]; for (int i = 0; i < NSH; i++) sh[i] = pool.get(i); return sampleOn(family, sh, r);
    }
    /** Même ensemble de formes, rôles et famille tirés à nouveau (mécanisme alternatif plausible sur les mêmes formes). */
    public static MacroWorld sampleOn(int family, int[] shapeSet, Random r) {
        List<Integer> l = new ArrayList<>(); for (int s : shapeSet) l.add(s); Collections.shuffle(l, r);
        MacroWorld w = new MacroWorld(family); for (int i = 0; i < NSH; i++) w.shapes[i] = l.get(i);
        int idx = 0;
        if (family == F12) {
            int c = w.shapes[idx++]; w.carrier[c] = true; w.grippable[c] = true; int t1 = w.shapes[idx++], t2 = w.shapes[idx++]; w.mech[t1] = CARRY; w.mech[t2] = TOUCH; w.need = 2;
        } else {
            int m = family; int nc = m == CARRY ? 1 + r.nextInt(2) : 0; for (int i = 0; i < nc; i++) { int c = w.shapes[idx++]; w.carrier[c] = true; w.grippable[c] = true; }
            int nt = 1 + r.nextInt(2); for (int i = 0; i < nt; i++) w.mech[w.shapes[idx++]] = m;
            if (m == SEQ) w.trigger = w.shapes[idx++];
        }
        int nd = 1 + r.nextInt(2);       // saisissables leurres
        for (int i = 0; i < nd && idx < NSH - 1; i++) w.grippable[w.shapes[idx++]] = true;
        return w;
    }
    /** Fabrique explicite (ajoutée après ICL-01a, comportement existant inchangé) : rôles imposés. carriers ⊂ saisissables ; targetMech : forme → mécanisme ; extraGrip : saisissables leurres. */
    public static MacroWorld custom(int family, int[] shapeSet, Collection<Integer> carriers, Map<Integer, Integer> targetMech, int trigger, Collection<Integer> extraGrip, int need) {
        MacroWorld w = new MacroWorld(family); System.arraycopy(shapeSet, 0, w.shapes, 0, NSH);
        for (int c : carriers) { w.carrier[c] = true; w.grippable[c] = true; }
        for (int g : extraGrip) w.grippable[g] = true;
        for (Map.Entry<Integer, Integer> e : targetMech.entrySet()) w.mech[e.getKey()] = e.getValue();
        w.trigger = trigger; w.need = need; return w;
    }
    public boolean required(int s) { return carrier[s] || mech[s] >= 0 || s == trigger; }
    /** Tire une disposition : toutes les formes sauf une non requise, ordre aléatoire ; réinitialise l'état. */
    public void newLayout(Random r) {
        List<Integer> nonReq = new ArrayList<>(); for (int s : shapes) if (!required(s)) nonReq.add(s);
        int drop = nonReq.get(r.nextInt(nonReq.size())); List<Integer> l = new ArrayList<>(); for (int s : shapes) if (s != drop) l.add(s);
        Collections.shuffle(l, r); layout = l.stream().mapToInt(Integer::intValue).toArray(); reset();
    }
    public void setLayout(int[] l) { layout = l.clone(); reset(); }
    public void reset() { handOn = -1; grip = -1; last = -1; nlit = 0; Arrays.fill(lit, false); steps = 0; }
    public boolean done() { return nlit >= need; }
    public MacroWorld cloneState() {
        MacroWorld w = new MacroWorld(family); System.arraycopy(shapes, 0, w.shapes, 0, NSH); System.arraycopy(grippable, 0, w.grippable, 0, POOL); System.arraycopy(carrier, 0, w.carrier, 0, POOL); System.arraycopy(mech, 0, w.mech, 0, POOL);
        w.trigger = trigger; w.need = need; w.layout = layout; w.handOn = handOn; w.grip = grip; w.last = last; w.nlit = nlit; w.lit = lit.clone(); w.steps = steps; return w;
    }
    private boolean present(int s) { for (int x : layout) if (x == s) return true; return false; }
    /** a = -1 : SAISIR/LÂCHER ; a ≥ 0 : REACH(forme a). Retourne les jetons d'événements (Tok). Action illégale (forme absente) : EV_NOTHING. */
    public int[] step(int a) {
        steps++;
        List<Integer> ev = new ArrayList<>();
        if (a >= 0) {
            if (!present(a)) { ev.add(Tok.EV_NOTHING); return toArr(ev); }
            handOn = a; ev.add(Tok.EV_HANDON); ev.add(Tok.shape(a));
            if (mech[a] == TOUCH && !lit[a]) { lit[a] = true; nlit++; ev.add(Tok.EV_LIT); ev.add(Tok.shape(a)); }
            else if (mech[a] == SEQ && !lit[a] && last >= 0 && last == trigger) { lit[a] = true; nlit++; ev.add(Tok.EV_LIT); ev.add(Tok.shape(a)); }
            last = a;
        } else {
            if (grip < 0) {
                if (handOn >= 0 && grippable[handOn]) { grip = handOn; ev.add(Tok.EV_GRIP); ev.add(Tok.shape(handOn)); }
                else if (handOn >= 0 && mech[handOn] == GRIPLIGHT && !lit[handOn]) { lit[handOn] = true; nlit++; ev.add(Tok.EV_LIT); ev.add(Tok.shape(handOn)); }
                else ev.add(Tok.EV_NOTHING);
            } else {
                int g = grip; grip = -1;
                if (handOn >= 0 && mech[handOn] == CARRY && carrier[g] && !lit[handOn]) { lit[handOn] = true; nlit++; ev.add(Tok.EV_LIT); ev.add(Tok.shape(handOn)); }
                else { ev.add(Tok.EV_DROP); ev.add(Tok.shape(handOn >= 0 ? handOn : g)); }
            }
            last = -2;
        }
        return toArr(ev);
    }
    private static int[] toArr(List<Integer> l) { int[] o = new int[l.size()]; for (int i = 0; i < o.length; i++) o[i] = l.get(i); return o; }
    /** Séquence optimale la plus courte (instrument : connaît le mécanisme) ; tirage aléatoire parmi les plus courtes. null si aucune dans H. */
    public int[] optimal(Random r) {
        List<Integer> acts = new ArrayList<>(); acts.add(-1); for (int s : layout) acts.add(s);
        ArrayDeque<Object[]> q = new ArrayDeque<>(); q.add(new Object[] { cloneState(), new int[0] });
        while (!q.isEmpty()) {
            Object[] cur = q.poll(); MacroWorld w = (MacroWorld) cur[0]; int[] p = (int[]) cur[1]; if (p.length >= H) continue;
            List<Integer> order = new ArrayList<>(acts); Collections.shuffle(order, r);
            for (int a : order) {
                MacroWorld w2 = w.cloneState(); w2.step(a); int[] p2 = Arrays.copyOf(p, p.length + 1); p2[p.length] = a;
                if (w2.done()) return p2; q.add(new Object[] { w2, p2 });
            }
        }
        return null;
    }
}
