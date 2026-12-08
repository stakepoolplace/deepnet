package fr.rcrn.icl;

import java.util.*;

/** Épisodes, politiques (expert, aléatoire, apprenant adaptatif), construction des contextes et des séquences de jetons. */
public final class IclData {
    private IclData() { }

    public static final class Ep {
        public int[] layout; public List<int[]> acts = new ArrayList<>(); public List<int[]> evs = new ArrayList<>(); public boolean ok;
        public int[] actions() { int[] a = new int[acts.size()]; for (int i = 0; i < a.length; i++) a[i] = acts.get(i)[0]; return a; }
    }
    public static long STEPS = 0;      // pas d'environnement simulés pour produire les données (coût d'interaction de génération)
    public static Ep run(MacroWorld w, int[] plan) {
        Ep e = new Ep(); e.layout = w.layout.clone();
        for (int a : plan) { if (w.done() || e.acts.size() >= MacroWorld.H) break; e.acts.add(new int[] { a }); e.evs.add(w.step(a)); STEPS++; }
        e.ok = w.done(); return e;
    }
    public static int[] randomPlan(MacroWorld w, Random r) {
        int[] p = new int[MacroWorld.H]; for (int i = 0; i < p.length; i++) { int k = r.nextInt(w.layout.length + 1); p[i] = k == 0 ? -1 : w.layout[k - 1]; } return p;
    }
    public static int[] expertPlan(MacroWorld w, Random r) { int[] p = w.optimal(r); return p == null ? new int[0] : p; }

    /** Apprenant adaptatif scripté : explore systématiquement (toucher, toucher+saisir, porter, toucher deux fois), mémorise ce qu'il observe, rejoue une séquence gagnante connue. Ne connaît ni la famille ni les rôles ;
     *  il connaît seulement l'espace des macro-séquences courtes (information privilégiée sur la FORME de l'espace de recherche, déclarée). */
    public static final class Learner {
        final Set<Integer> grip = new HashSet<>(); final Set<String> tried = new HashSet<>(); final List<int[]> succ = new ArrayList<>(); List<int[]> pending = new ArrayList<>();
        static String key(int[] c) { return Arrays.toString(c); }
        static boolean allPresent(int[] seq, int[] lay) { for (int a : seq) { if (a < 0) continue; boolean f = false; for (int x : lay) if (x == a) f = true; if (!f) return false; } return true; }
        public int[] plan(MacroWorld w, Random r) {
            pending = new ArrayList<>(); for (int[] s : succ) if (allPresent(s, w.layout)) return s;
            int[] lay = w.layout; List<int[]> c = new ArrayList<>();
            for (int s : lay) c.add(new int[] { s }); for (int s : lay) c.add(new int[] { s, -1 });
            for (int g : grip) if (allPresent(new int[] { g }, lay)) for (int t : lay) if (t != g) c.add(new int[] { g, -1, t, -1 });
            for (int a : lay) for (int b : lay) if (a != b) c.add(new int[] { a, b });
            List<Integer> plan = new ArrayList<>();
            for (int[] x : c) { if (tried.contains(key(x))) continue; if (plan.size() + x.length <= MacroWorld.H) { for (int a : x) plan.add(a); pending.add(x); } if (plan.size() >= MacroWorld.H) break; }
            if (plan.isEmpty()) return randomPlan(w, r);
            int[] o = new int[plan.size()]; for (int i = 0; i < o.length; i++) o[i] = plan.get(i); return o;
        }
        public void observe(Ep e) {
            for (int[] x : pending) tried.add(key(x));
            for (int i = 0; i < e.acts.size(); i++) for (int j = 0; j + 1 < e.evs.get(i).length; j++) if (e.evs.get(i)[j] == Tok.EV_GRIP) grip.add(e.evs.get(i)[j + 1] - Tok.SHAPE0);
            if (e.ok) { int[] a = e.actions(); boolean dup = false; for (int[] s : succ) if (Arrays.equals(s, a)) dup = true; if (!dup) succ.add(a); }
        }
    }

    // ---- jetons ----
    public static void prompt(List<Integer> t, int[] layout) { t.add(Tok.EP); for (int s : layout) t.add(Tok.shape(s)); }
    public static void body(List<Integer> t, Ep e, boolean maskEvents) {
        for (int i = 0; i < e.acts.size(); i++) {
            int a = e.acts.get(i)[0]; if (a < 0) t.add(Tok.ACT_G); else { t.add(Tok.ACT_R); t.add(Tok.shape(a)); }
            if (maskEvents) t.add(Tok.EV_NOTHING); else for (int x : e.evs.get(i)) t.add(x);
        }
        t.add(e.ok ? Tok.OK : Tok.FAIL);
    }
    public static void episode(List<Integer> t, Ep e, boolean maskEvents) { prompt(t, e.layout); body(t, e, maskEvents); }
    public static int[] arr(List<Integer> l) { int[] o = new int[l.size()]; for (int i = 0; i < o.length; i++) o[i] = l.get(i); return o; }

    // ---- contextes (listes d'épisodes) ----
    public static List<Ep> demos(MacroWorld w, int k, Random r) {
        List<Ep> l = new ArrayList<>(); for (int i = 0; i < k; i++) { w.newLayout(r); l.add(run(w, expertPlan(w, r))); } return l;
    }
    public static List<Ep> history(MacroWorld w, int k, Random r, Learner L) {
        List<Ep> l = new ArrayList<>(); for (int i = 0; i < k; i++) { w.newLayout(r); Ep e = run(w, L.plan(w, r)); L.observe(e); l.add(e); } return l;
    }
    public static List<Ep> randomEps(MacroWorld w, int k, Random r) {
        List<Ep> l = new ArrayList<>(); for (int i = 0; i < k; i++) { w.newLayout(r); l.add(run(w, randomPlan(w, r))); } return l;
    }
    /** Observations explicitement incompatibles : l'épisode se termine par OK mais les événements d'allumage sont remplacés par un dépôt. */
    public static List<Ep> incompatible(List<Ep> src) {
        List<Ep> out = new ArrayList<>();
        for (Ep e : src) { Ep f = new Ep(); f.layout = e.layout; f.acts = e.acts; f.ok = e.ok; for (int[] ev : e.evs) { int[] c = ev.clone(); for (int j = 0; j < c.length; j++) if (c[j] == Tok.EV_LIT) c[j] = Tok.EV_DROP; f.evs.add(c); } out.add(f); }
        return out;
    }
    public static int[] sequence(List<Ep> ctx, int[] queryLayout, boolean maskEvents, int[] outFrom) {
        List<Integer> t = new ArrayList<>(); t.add(Tok.BOS); for (Ep e : ctx) episode(t, e, maskEvents); t.add(Tok.SEP); prompt(t, queryLayout); outFrom[0] = t.size(); return arr(t);
    }
}
