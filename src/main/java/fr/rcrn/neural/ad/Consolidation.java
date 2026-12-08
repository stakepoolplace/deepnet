package fr.rcrn.neural.ad;

import java.io.*;
import java.util.*;

/**
 * Consolidation générique des paramètres (Elastic Weight Consolidation et variantes), indépendante de l'architecture : opère sur un {@link ParamStore}.
 * <p>Pénalité : P(θ) = ½ Σ_r Σ_i λ_i F_{r,i} (θ_i − θ*_{r,i})², donc gradient EWC[i] = λ_i · F_i · (θ_i − θ*_i) (somme sur les enregistrements r).
 * <ul>
 * <li><b>CLASSIC</b> (Kirkpatrick et al. 2017) : un enregistrement par tâche (ancre θ* = paramètres à la fin de la tâche, Fisher propre) ; stockage linéaire en nombre de tâches.</li>
 * <li><b>ONLINE</b> (Schwarz et al. 2018, éq. 8–9) : un seul enregistrement ; F*_k = γ F*_{k−1} + F_k ; ancre = paramètres actuels après consolidation ; stockage constant. γ = 1 équivaut à la pénalité unique de Huszár (Fisher sommée, dernière ancre).</li>
 * </ul>
 * <p>Fisher diagonale (estimateurs) : SAMPLED = cibles tirées de la distribution prédictive du modèle (Fisher « vraie ») ; EMPIRICAL = cibles observées (Fisher empirique). Unité : TOKEN (une rétropropagation par ligne supervisée) ou SEQUENCE (somme des pertes des lignes supervisées).
 * Les carrés sont pris par échantillon (jamais le carré d'un gradient moyen). Les poids ne sont pas modifiés ; les gradients présents sont conservés.
 * <p>Limites : la Fisher diagonale est une approximation locale (Laplace), pas une mesure exacte de la contribution fonctionnelle ; EWC ne résout pas l'oubli catastrophique de façon universelle ; avec Adam, la raideur effective du ressort est renormalisée par l'estimation du second moment.
 * Les paramètres sont identifiés par leur NOM (uniques) et dédoublonnés par identité d'objet ; un paramètre absent d'un enregistrement (ajouté après) n'est pas pénalisé (ancre implicite = valeur courante, Fisher nulle).
 */
public final class Consolidation {
    public enum Mode { CLASSIC, ONLINE }
    public enum Norm { NONE, MEAN, MAX }
    public enum Estimator { SAMPLED, EMPIRICAL }
    public enum Unit { TOKEN, SEQUENCE }

    /** Source d'échantillons pour la Fisher : logits [lignes × classes] après un passage avant (le gradient est calculé par le composant). */
    public interface FisherData { int size(); Mat logits(int i); int[] rows(int i); int[] observed(int i); }

    private static final class Rec { String label; Map<String, double[]> anchor = new LinkedHashMap<>(), fisher = new LinkedHashMap<>(); }

    private final ParamStore ps;
    private Mode mode = Mode.CLASSIC; private double gamma = 1.0, lambda = 0.0; private boolean enabled = true; private Norm norm = Norm.NONE;
    private final List<Rec> recs = new ArrayList<>(); private final Map<String, Double> groupMult = new LinkedHashMap<>();
    private final Map<String, double[]> frozen = new LinkedHashMap<>(); private final List<String> frozenPrefixes = new ArrayList<>();

    public Consolidation(ParamStore ps) {
        this.ps = ps; Set<String> seen = new HashSet<>(); for (Param p : unique()) if (!seen.add(p.name)) throw new IllegalStateException("nom de paramètre dupliqué : " + p.name);
    }
    private List<Param> unique() { List<Param> out = new ArrayList<>(); Set<Param> ids = Collections.newSetFromMap(new IdentityHashMap<>()); for (Param p : ps.all()) if (ids.add(p)) out.add(p); return out; }

    // ---- configuration ----
    public Consolidation mode(Mode m, double gamma) { this.mode = m; this.gamma = gamma; return this; }
    public Consolidation lambda(double l) { this.lambda = l; return this; }
    public Consolidation normalization(Norm n) { this.norm = n; return this; }
    public Consolidation enabled(boolean e) { this.enabled = e; return this; }
    public boolean isEnabled() { return enabled; }
    /** Multiplicateur de λ pour les paramètres dont le nom commence par prefix (plus long préfixe gagnant) : consolidation propre à un sous-système. */
    public Consolidation groupMultiplier(String prefix, double mult) { groupMult.put(prefix, mult); return this; }
    public double lambdaFor(String name) { String best = null; for (String k : groupMult.keySet()) if (name.startsWith(k) && (best == null || k.length() > best.length())) best = k; return lambda * (best == null ? 1.0 : groupMult.get(best)); }
    /** Gèle les paramètres dont le nom commence par prefix : leur gradient est annulé (maskFrozenGradients) et leurs valeurs restaurées après le pas (enforceFrozen). */
    public Consolidation freeze(String prefix) { frozenPrefixes.add(prefix); for (Param p : unique()) if (p.name.startsWith(prefix)) frozen.put(p.name, p.v.clone()); return this; }
    public Consolidation unfreezeAll() { frozenPrefixes.clear(); frozen.clear(); return this; }
    private boolean isFrozen(Param p) { for (String f : frozenPrefixes) if (p.name.startsWith(f)) return true; return false; }
    public void maskFrozenGradients() { for (Param p : unique()) if (isFrozen(p)) Arrays.fill(p.g, 0.0); }
    public void enforceFrozen() { for (Param p : unique()) if (isFrozen(p)) { double[] v = frozen.get(p.name); if (v == null) { frozen.put(p.name, p.v.clone()); } else System.arraycopy(v, 0, p.v, 0, v.length); } }

    // ---- estimation de la Fisher diagonale ----
    /** Fisher diagonale moyenne par unité (token ou séquence) sur n échantillons (cyclique). Ne modifie ni les poids ni les gradients existants. Retourne la Fisher brute (non normalisée) par nom de paramètre. */
    public Map<String, double[]> estimateFisher(FisherData d, int n, Estimator est, Unit unit, long seed) {
        List<Param> ps0 = unique(); Map<String, double[]> saved = new LinkedHashMap<>(); for (Param p : ps0) saved.put(p.name, p.g.clone());
        Map<String, double[]> F = new LinkedHashMap<>(); for (Param p : ps0) F.put(p.name, new double[p.v.length]); Random rnd = new Random(seed); long units = 0;
        for (int s = 0; s < n; s++) {
            int idx = s % d.size();
            if (unit == Unit.SEQUENCE) { Tape.reset(); Mat lg = d.logits(idx); int[] rows = d.rows(idx); int[] t = targets(lg, rows, d.observed(idx), est, rnd); zero(ps0); Mat l = Ops.crossEntropyRows(Ops.gatherRows(lg, rows), t); Tape.backward(Ops.scale(l, rows.length)); acc(ps0, F); units++; }
            else { int[] rows = d.rows(idx); for (int k = 0; k < rows.length; k++) { Tape.reset(); Mat lg = d.logits(idx); int[] r1 = { rows[k] }; int[] t = targets(lg, r1, new int[] { d.observed(idx)[k] }, est, rnd); zero(ps0); Tape.backward(Ops.crossEntropyRows(Ops.gatherRows(lg, r1), t)); acc(ps0, F); units++; } }
        }
        for (double[] f : F.values()) for (int i = 0; i < f.length; i++) f[i] /= Math.max(1, units);
        for (Param p : ps0) System.arraycopy(saved.get(p.name), 0, p.g, 0, p.g.length);
        return F;
    }
    private static int[] targets(Mat lg, int[] rows, int[] observed, Estimator est, Random rnd) {
        int[] t = new int[rows.length]; for (int k = 0; k < rows.length; k++) { if (est == Estimator.EMPIRICAL) t[k] = observed[k]; else { int c = lg.c; double mx = Double.NEGATIVE_INFINITY; for (int j = 0; j < c; j++) mx = Math.max(mx, lg.v[rows[k] * c + j]); double z = 0; double[] p = new double[c]; for (int j = 0; j < c; j++) { p[j] = Math.exp(lg.v[rows[k] * c + j] - mx); z += p[j]; } double u = rnd.nextDouble() * z, a = 0; int pick = c - 1; for (int j = 0; j < c; j++) { a += p[j]; if (u <= a) { pick = j; break; } } t[k] = pick; } } return t;
    }
    private static void zero(List<Param> l) { for (Param p : l) Arrays.fill(p.g, 0.0); }
    private static void acc(List<Param> l, Map<String, double[]> F) { for (Param p : l) { double[] f = F.get(p.name); for (int i = 0; i < f.length; i++) f[i] += p.g[i] * p.g[i]; } }

    // ---- consolidation (enregistrement des ancres et importances) ----
    /** Enregistre une consolidation avec la Fisher donnée (normalisée selon Norm) ; l'ancre est la valeur COURANTE des paramètres. ONLINE : F* = γ F* + F ; CLASSIC : nouvel enregistrement. */
    public void consolidate(Map<String, double[]> fisher, String label) {
        Map<String, double[]> f = normalize(fisher); Map<String, double[]> anchor = new LinkedHashMap<>(); for (Param p : unique()) anchor.put(p.name, p.v.clone());
        if (mode == Mode.ONLINE) {
            Rec r = recs.isEmpty() ? new Rec() : recs.get(0); if (recs.isEmpty()) recs.add(r); r.label = label;
            for (Param p : unique()) { double[] old = r.fisher.get(p.name); double[] nw = f.get(p.name); double[] acc = new double[p.v.length]; for (int i = 0; i < acc.length; i++) acc[i] = (old == null ? 0 : gamma * old[i]) + (nw == null ? 0 : nw[i]); r.fisher.put(p.name, acc); }
            r.anchor = anchor;
        } else { Rec r = new Rec(); r.label = label; for (Param p : unique()) { double[] nw = f.get(p.name); r.fisher.put(p.name, nw == null ? new double[p.v.length] : nw.clone()); } r.anchor = anchor; recs.add(r); }
    }
    /** Contrôle L2 uniforme : Fisher = 1 pour tous les paramètres, normalisée de la même façon (moyenne 1 avec Norm.MEAN). */
    public Map<String, double[]> uniformFisher() { Map<String, double[]> F = new LinkedHashMap<>(); for (Param p : unique()) { double[] f = new double[p.v.length]; Arrays.fill(f, 1.0); F.put(p.name, f); } return F; }
    /** Contrôle : permutation aléatoire des valeurs de Fisher (sur l'ensemble des paramètres) ; la distribution des valeurs est conservée, leur association aux poids est détruite. */
    public Map<String, double[]> permutedFisher(Map<String, double[]> F, long seed) { List<double[]> arrs = new ArrayList<>(F.values()); int tot = 0; for (double[] a : arrs) tot += a.length; double[] all = new double[tot]; int k = 0; for (double[] a : arrs) for (double x : a) all[k++] = x; Random r = new Random(seed); for (int i = tot - 1; i > 0; i--) { int j = r.nextInt(i + 1); double t = all[i]; all[i] = all[j]; all[j] = t; } Map<String, double[]> out = new LinkedHashMap<>(); k = 0; for (Map.Entry<String, double[]> e : F.entrySet()) { double[] a = new double[e.getValue().length]; for (int i = 0; i < a.length; i++) a[i] = all[k++]; out.put(e.getKey(), a); } return out; }
    private Map<String, double[]> normalize(Map<String, double[]> F) {
        double sum = 0, mx = 0; long n = 0; for (double[] a : F.values()) for (double x : a) { if (x < 0 || Double.isNaN(x) || Double.isInfinite(x)) throw new IllegalStateException("Fisher invalide"); sum += x; mx = Math.max(mx, x); n++; }
        double div = norm == Norm.MEAN ? (sum / Math.max(1, n)) : norm == Norm.MAX ? mx : 1.0; if (div <= 0) div = 1.0; Map<String, double[]> out = new LinkedHashMap<>();
        for (Map.Entry<String, double[]> e : F.entrySet()) { double[] a = e.getValue().clone(); for (int i = 0; i < a.length; i++) a[i] /= div; out.put(e.getKey(), a); } return out;
    }
    public void reset() { recs.clear(); }
    public int records() { return recs.size(); }
    public Map<String, double[]> cumulativeFisher() { Map<String, double[]> out = new LinkedHashMap<>(); for (Rec r : recs) for (Map.Entry<String, double[]> e : r.fisher.entrySet()) { double[] a = out.computeIfAbsent(e.getKey(), k -> new double[e.getValue().length]); for (int i = 0; i < a.length; i++) a[i] += e.getValue()[i]; } return out; }

    // ---- pénalité et gradient ----
    public double penalty() {
        if (!enabled || lambda == 0.0) return 0.0; double s = 0; for (Rec r : recs) for (Param p : unique()) { double[] f = r.fisher.get(p.name), a = r.anchor.get(p.name); if (f == null || a == null || isFrozen(p)) continue; double l = lambdaFor(p.name); for (int i = 0; i < p.v.length; i++) { double d = p.v[i] - a[i]; s += 0.5 * l * f[i] * d * d; } } return s;
    }
    /** Ajoute λ F (θ − θ*) au gradient courant (à appeler après la mise à l'échelle par la taille de lot, avant le clipping et le pas d'optimisation). Sans effet si désactivé ou λ = 0. */
    public void addGradient() {
        if (!enabled || lambda == 0.0) return; for (Rec r : recs) for (Param p : unique()) { double[] f = r.fisher.get(p.name), a = r.anchor.get(p.name); if (f == null || a == null || isFrozen(p)) continue; double l = lambdaFor(p.name); for (int i = 0; i < p.v.length; i++) p.g[i] += l * f[i] * (p.v[i] - a[i]); }
    }
    /** Mémoire de consolidation en nombre de doubles (ancres + Fisher). */
    public long memoryDoubles() { long n = 0; for (Rec r : recs) { for (double[] a : r.anchor.values()) n += a.length; for (double[] a : r.fisher.values()) n += a.length; } return n; }

    // ---- sauvegarde / restauration ----
    public void save(File f) throws IOException {
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(f)))) {
            o.writeInt(0xEC0C0001); o.writeInt(mode.ordinal()); o.writeDouble(gamma); o.writeDouble(lambda); o.writeInt(norm.ordinal()); o.writeBoolean(enabled); o.writeInt(recs.size());
            for (Rec r : recs) { o.writeUTF(r.label == null ? "" : r.label); o.writeInt(r.fisher.size()); for (String k : r.fisher.keySet()) { o.writeUTF(k); double[] a = r.anchor.get(k), fi = r.fisher.get(k); o.writeInt(fi.length); for (double x : a) o.writeDouble(x); for (double x : fi) o.writeDouble(x); } }
            o.writeInt(groupMult.size()); for (Map.Entry<String, Double> e : groupMult.entrySet()) { o.writeUTF(e.getKey()); o.writeDouble(e.getValue()); }
        }
    }
    public void restore(File f) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            if (in.readInt() != 0xEC0C0001) throw new IOException("format"); mode = Mode.values()[in.readInt()]; gamma = in.readDouble(); lambda = in.readDouble(); norm = Norm.values()[in.readInt()]; enabled = in.readBoolean(); recs.clear(); int n = in.readInt();
            Map<String, Integer> sizes = new HashMap<>(); for (Param p : unique()) sizes.put(p.name, p.v.length);
            for (int k = 0; k < n; k++) { Rec r = new Rec(); r.label = in.readUTF(); int m = in.readInt(); for (int j = 0; j < m; j++) { String name = in.readUTF(); int len = in.readInt(); double[] a = new double[len], fi = new double[len]; for (int i = 0; i < len; i++) a[i] = in.readDouble(); for (int i = 0; i < len; i++) fi[i] = in.readDouble(); Integer want = sizes.get(name); if (want == null || want != len) throw new IOException("paramètre absent ou de forme différente : " + name); r.anchor.put(name, a); r.fisher.put(name, fi); } recs.add(r); }
            groupMult.clear(); int g = in.readInt(); for (int i = 0; i < g; i++) groupMult.put(in.readUTF(), in.readDouble());
        }
    }
}
