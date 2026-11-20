package fr.rcrn.world.cest;

import fr.rcrn.diagnostics.RecursiveTests;
import fr.rcrn.math.*;

import java.util.*;

/**
 * Jeux de test « POURSUITE CONDITIONNÉE PAR L'OBJECTIF » (familles G-1 à G-10). Classe VOISINE de {@link CestGenerator} : elle n'en modifie ni le
 * comportement ni l'état aléatoire (corpus d'entraînement identiques à graine égale), n'ajoute AUCUN jeton ni type de relation au vocabulaire
 * (l'encodeur est fixe : ajouter un jeton invaliderait tous les modèles entraînés).
 *
 * Graines RÉSERVÉES : {@link #BASE_SEED} + indice de cellule (injectif, 0..439), donc toutes >= 9 400 000 et distinctes des graines 9 100 000+ de
 * {@link RecursiveTests}. Disjonction vérifiée PAR SIGNATURE (objectif + sujet + faits) contre : corpus d'entraînement (graines 1 à 3, régimes MAIN,
 * PHYSICAL_ONLY, PHYSICAL_ONLY_DISTRACTORS, validation, exposition), jeux de test historiques (CestData) et jeux 9 100 000 (RecursiveTests).
 *
 * La trace de référence (oracle) est calculée par l'exécuteur typé ({@link ArithmeticExecutor}) : elle sert UNIQUEMENT à générer et à vérifier.
 *
 * LIMITE documentée : « relations inédites » = TOPOLOGIES inédites (ordre des faits, positions, branches imbriquées), jamais un nouveau type de
 * relation ni un nouveau mot de relation (impossible sans changer le vocabulaire).
 */
public final class GoalGenerator {
    private GoalGenerator() { }

    public static final long BASE_SEED = 9_400_000L;
    public static final int PER_CELL = 100;
    public static final List<String> FAMILIES = List.of("G-1", "G-2a", "G-2b", "G-3", "G-4", "G-5", "G-6", "G-7", "G-8", "G-9", "G-10");
    public static final List<CestGenerator.Dom> DOMS = List.of(CestGenerator.Dom.PHYS, CestGenerator.Dom.TEMP_NATIVE);
    public static final int MAX_LEN = 5;
    /** Familles STRUCTURELLES INÉDITES (pré-enregistrement RELATIONAL_RELIABILITY) : absentes de tout corpus d'entraînement. */
    public static final List<String> FAMILIES_H = List.of("H-1", "H-2", "H-3", "H-4", "H-5", "H-6");
    public static final long H_BASE_SEED = 9_700_000L;
    /** Longueurs évaluées par famille H (H-5 : 6 et 7 ; la limite maxSteps = 8 interdit 8 pas arithmétiques + la lecture finale). */
    public static List<Integer> lengthsH(String fam) { return fam.equals("H-5") ? List.of(6, 7) : List.of(2, 3, 4); }

    /** Conditions : jetons d'entraînement ou NEW (identifiants inédits), topologie usuelle (mélange uniforme) ou inédite. */
    public enum Cond {
        STD(false, false), NEWID(true, false), TOPO(false, true), NEWID_TOPO(true, true);
        public final boolean newIds, novelTopology;
        Cond(boolean n, boolean t) { newIds = n; novelTopology = t; }
    }

    /**
     * Un épisode de test et ses méta-données. {@code breakAt} = k (G-9 : la relation entre le modificateur k et le précédent est supprimée, 1..L-1),
     * 0 sinon. {@code chainFacts} = indices de faits de la chaîne PERTINENTE (base + modificateurs atteignables depuis l'objectif).
     */
    public record GoalEpisode(String family, CestGenerator.Dom dom, Cond cond, int length, int breakAt, CestScenario sc, Set<Integer> chainFacts) { }

    /** G-4 (branche plus courte) et G-9 (rupture à la position k >= 1) n'existent pas pour L = 1. */
    public static boolean applicable(String fam, int len) { return !(len < 2 && (fam.equals("G-4") || fam.equals("G-9"))); }

    public static String cellKey(Cond c, CestGenerator.Dom d, String fam, int len) { return c + "|" + d + "|" + fam + "|L" + len; }

    public static long cellSeed(Cond c, CestGenerator.Dom d, String fam, int len) {
        if (FAMILIES_H.contains(fam)) return BASE_SEED + 1000 + ((c.ordinal() * DOMS.size() + DOMS.indexOf(d)) * FAMILIES_H.size() + FAMILIES_H.indexOf(fam)) * 10 + len;
        int idx = ((c.ordinal() * DOMS.size() + DOMS.indexOf(d)) * FAMILIES.size() + FAMILIES.indexOf(fam)) * MAX_LEN + (len - 1);
        return BASE_SEED + idx;
    }

    /** Signature sans famille (comparable à celle de tous les jeux existants). */
    public static String signature(CestScenario s) {
        StringBuilder sb = new StringBuilder(s.goalConcept + "|" + s.goalSubject);
        for (CestFact f : s.facts) sb.append("|").append(f);
        return sb.toString();
    }

    // ------------------------------------------------------------------------------------------------------ signatures existantes
    private static Set<String> existing;

    /** Signatures de tout ce que les modèles ont pu voir à l'entraînement, et de tous les jeux de test historiques (calculé une fois). */
    public static synchronized Set<String> existingSignatures() {
        if (existing != null) return existing;
        Set<String> t = new HashSet<>();
        for (long seed : new long[] { 1, 2, 3 }) {
            for (CestData.Regime rg : CestData.Regime.values()) {
                CestData d = new CestData(seed, 500, rg);
                for (CestSession s : d.train) for (CestScenario e : s.episodes) t.add(signature(e));
                for (CestSession s : d.validation) for (CestScenario e : s.episodes) t.add(signature(e));
                for (CestScenario e : d.exposure) t.add(signature(e));
                for (List<CestSession> l : d.tests.values()) for (CestSession s : l) for (CestScenario e : s.episodes) t.add(signature(e));
                for (List<CestSession> l : d.extraTests.values()) for (CestSession s : l) for (CestScenario e : s.episodes) t.add(signature(e));
            }
        }
        for (List<CestScenario> l : RecursiveTests.build().values()) for (CestScenario e : l) t.add(signature(e));
        existing = t;
        return t;
    }

    // ------------------------------------------------------------------------------------------------------ génération
    private static final class Gen {
        final Random r;
        Gen(long seed) { r = new Random(seed); }
        int rnd(int lo, int hi) { return lo + r.nextInt(hi - lo + 1); }
        <T> T pick(List<T> l) { return l.get(r.nextInt(l.size())); }
    }

    private static CestFact fact(String subject, String predicate, TypedValue v) {
        return new CestFact(subject, predicate, CestVocabulary.num(v.number()), CestVocabulary.unitConcept(v.unit()), v);
    }

    private static final List<String> ROLES_MIXED = CestVocabulary.ROLES_TRAIN;

    private static final class Build {
        final List<CestFact> logical = new ArrayList<>();
        final List<int[]> follows = new ArrayList<>();   // sur indices logiques : {suivant, précédent}
        int add(CestFact f) { logical.add(f); return logical.size() - 1; }
    }

    private static String word(Gen g, CestGenerator.Dom dom, boolean sub) {
        return dom == CestGenerator.Dom.PHYS ? (sub ? g.pick(List.of("REL_MINUS", "TAKEN_AWAY")) : g.pick(List.of("REL_PLUS", "ADDED_TO"))) : (sub ? "BEFORE_BY" : "AFTER_BY");
    }

    private static CestFact modifier(Gen g, CestGenerator.Dom dom, boolean sub, String unit, List<String> roles) {
        String w = word(g, dom, sub);
        return dom == CestGenerator.Dom.PHYS ? fact(CestVocabulary.AJUST, w, TypedValue.quantity(g.rnd(1, 5), unit))
                : fact(g.pick(roles), w, TypedValue.duration(g.rnd(1, 2), "HEURES"));
    }

    private static CestFact baseFact(Gen g, CestGenerator.Dom dom, String subject, String unit) {
        return dom == CestGenerator.Dom.PHYS ? fact(subject, CestVocabulary.HAS_VALUE, TypedValue.quantity(g.rnd(15, 30), unit))
                : fact(subject, CestVocabulary.AT_TIME, TypedValue.clock(g.rnd(8, 16)));
    }

    /** Chaîne concurrente (base d'un AUTRE sujet) ; en topologie inédite, ajoute une branche imbriquée (second successeur d'un nœud). */
    private static List<Integer> competing(Gen g, Build b, CestGenerator.Dom dom, String subject, String unit, int len, List<String> roles, boolean nested) {
        int prev = b.add(baseFact(g, dom, subject, unit));
        List<Integer> nodes = new ArrayList<>(List.of(prev));
        for (int i = 0; i < len; i++) {
            int m = b.add(modifier(g, dom, g.r.nextBoolean(), unit, roles));
            b.follows.add(new int[] { m, prev });
            prev = m;
            nodes.add(m);
        }
        if (nested && len >= 1) {
            int j = g.r.nextInt(len);                                      // nœud ayant déjà un successeur : base ou modificateur non terminal
            int side = b.add(modifier(g, dom, g.r.nextBoolean(), unit, roles));
            b.follows.add(new int[] { side, nodes.get(j) });
        }
        return nodes;
    }

    private static GoalEpisode make(Cond cond, CestGenerator.Dom dom, String fam, int len, Gen g, int idx) {
        boolean temporal = dom != CestGenerator.Dom.PHYS;
        List<String> roles = cond.newIds ? CestVocabulary.ROLES_NEW : CestVocabulary.ROLES_TRAIN;
        for (int attempt = 0; attempt < 20000; attempt++) {
            try {
                // ---- sujets disponibles pour les bases (le premier est celui de l'objectif)
                List<String> subjects = new ArrayList<>();
                Map<String, String> units = new HashMap<>();
                if (temporal) {
                    List<String> own = new ArrayList<>(cond.newIds ? CestVocabulary.EVENTS_NEW : CestVocabulary.EVENTS_TRAIN);
                    List<String> other = new ArrayList<>(cond.newIds ? CestVocabulary.EVENTS_TRAIN : CestVocabulary.EVENTS_NEW);   // seulement 3 événements par surface : complément pour les bases parasites
                    Collections.shuffle(own, g.r);
                    Collections.shuffle(other, g.r);
                    subjects.addAll(own);
                    subjects.addAll(other);
                } else {
                    Map<String, String> m = cond.newIds ? CestVocabulary.PHYS_NEW : CestVocabulary.PHYS_TRAIN;
                    subjects.addAll(m.keySet());
                    Collections.shuffle(subjects, g.r);
                    units.putAll(m);
                }
                String goalSubject = subjects.get(0);
                String unit = temporal ? null : units.get(goalSubject);
                Build b = new Build();
                int base = b.add(baseFact(g, dom, goalSubject, unit));
                // ---- chaîne pertinente
                List<Operation> ops = new ArrayList<>();
                List<Integer> mods = new ArrayList<>();
                int prev = base;
                for (int i = 0; i < len; i++) {
                    boolean sub = g.r.nextBoolean();
                    ops.add(sub ? Operation.SUB : Operation.ADD);
                    int m = b.add(modifier(g, dom, sub, unit, roles));
                    mods.add(m);
                    b.follows.add(new int[] { m, prev });
                    prev = m;
                }
                int breakAt = 0;
                if (fam.equals("G-9")) {
                    breakAt = 1 + idx % (len - 1);                                // k = 1..L-1 : le modificateur k (0-based) ne suit plus le précédent
                    int cut = mods.get(breakAt);
                    b.follows.removeIf(f -> f[0] == cut);
                }
                // ---- éléments propres à la famille
                int distractorMods = 0, unrelated = 0, cross = 0, bare = 0, cycle = 0, forcedCross = 0;
                boolean sameUnit = false, compCycle = false, mixed = false;
                List<Integer> compNodes = new ArrayList<>();
                int[] comp = new int[0];
                switch (fam) {
                    case "G-1", "G-9" -> { }
                    case "G-2a" -> distractorMods = 1;
                    case "G-2b" -> distractorMods = 3;
                    case "G-3" -> comp = new int[] { len };
                    case "G-4" -> comp = new int[] { len - 1 };
                    case "G-5" -> comp = new int[] { len + 2 };
                    case "G-6" -> { distractorMods = 2; unrelated = 1; cross = 4; }
                    case "G-7" -> cycle = 2 + idx % 2;
                    case "G-8" -> { comp = new int[] { 1, len, len + 2 }; }
                    case "G-10" -> bare = 2;
                    case "H-1" -> { comp = new int[] { len }; sameUnit = true; }                                  // concurrente aux MÊMES mots et unités
                    case "H-2" -> { comp = new int[] { len + 3 + idx % 3 }; compCycle = true; }                    // concurrente longue, avec cycle interne
                    case "H-3" -> { comp = new int[] { len }; cross = 6; forcedCross = 2; }                        // bruit relationnel dense, y compris entre chaîne pertinente et concurrente
                    case "H-4" -> { distractorMods = 6; comp = new int[] { len, len + 1 }; unrelated = 2; }       // forte densité
                    case "H-5" -> comp = idx % 2 == 0 ? new int[0] : new int[] { len };                           // chaînes longues, propres ou avec un concurrent
                    case "H-6" -> { comp = new int[] { len }; mixed = true; }                                      // concurrente d'un AUTRE domaine
                    default -> throw new IllegalArgumentException(fam);
                }
                int ns = 1;                                                       // prochain sujet de base libre
                for (int cl : comp) {
                    String s2 = subjects.get(ns++);
                    List<Integer> cn;
                    if (mixed) {                                                    // H-6 : chaîne concurrente d'un autre domaine
                        CestGenerator.Dom od = temporal ? CestGenerator.Dom.PHYS : CestGenerator.Dom.TEMP_NATIVE;
                        List<String> ps = new ArrayList<>(CestVocabulary.PHYS_TRAIN.keySet());
                        String os = temporal ? ps.get(g.r.nextInt(ps.size())) : CestVocabulary.EVENTS_TRAIN.get(g.r.nextInt(CestVocabulary.EVENTS_TRAIN.size()));
                        cn = competing(g, b, od, os, temporal ? CestVocabulary.PHYS_TRAIN.get(os) : null, cl, ROLES_MIXED, false);
                    } else cn = competing(g, b, dom, s2, temporal ? null : (sameUnit ? unit : units.get(s2)), cl, roles, cond.novelTopology);
                    if (compCycle && cn.size() > 2) b.follows.add(new int[] { cn.get(1), cn.get(cn.size() - 1) });   // le premier modificateur suit le dernier : cycle
                    compNodes.addAll(cn);
                }
                for (int i = 0; i < bare; i++) { String s2 = subjects.get(ns++); b.add(baseFact(g, dom, s2, temporal ? null : units.get(s2))); }
                for (int i = 0; i < distractorMods; i++) b.add(modifier(g, dom, g.r.nextBoolean(), unit, roles));
                for (int i = 0; i < unrelated; i++) {
                    String s2 = subjects.get(1 + g.r.nextInt(subjects.size() - 1));
                    b.add(temporal ? fact(s2, CestVocabulary.AT_TIME, TypedValue.clock(g.rnd(0, 23)))
                            : fact(s2, CestVocabulary.HAS_VALUE, TypedValue.quantity(g.rnd(1, 30), units.get(s2))));
                }
                if (cycle > 0) {                                                   // cycle de séquence entre modificateurs DISTRACTEURS
                    int[] c = new int[cycle];
                    for (int i = 0; i < cycle; i++) c[i] = b.add(modifier(g, dom, g.r.nextBoolean(), unit, roles));
                    for (int i = 0; i < cycle; i++) b.follows.add(new int[] { c[(i + 1) % cycle], c[i] });
                }
                int n = b.logical.size();
                List<int[]> crossL = new ArrayList<>();
                if (forcedCross > 0 && !compNodes.isEmpty()) {
                    List<Integer> rel = new ArrayList<>(); rel.add(base); rel.addAll(mods);
                    for (int i = 0; i < forcedCross; i++) crossL.add(new int[] { rel.get(g.r.nextInt(rel.size())), compNodes.get(g.r.nextInt(compNodes.size())) });
                }
                for (int tries = 0; crossL.size() < cross && n >= 4 && tries < 200; tries++) {      // exactement `cross` relations transversales distinctes, entre faits non consécutifs
                    int i = g.r.nextInt(n), j = g.r.nextInt(n);
                    if (i == j) continue;
                    boolean consecutive = false;
                    for (int[] f : b.follows) if ((f[0] == i && f[1] == j) || (f[0] == j && f[1] == i)) consecutive = true;
                    for (int[] f : crossL) if ((f[0] == i && f[1] == j) || (f[0] == j && f[1] == i)) consecutive = true;
                    if (!consecutive) crossL.add(new int[] { i, j });
                }
                // ---- positions des faits
                Integer[] perm = order(n, base, mods, cond.novelTopology, g);
                int[] pos = new int[n];
                for (int p = 0; p < n; p++) pos[perm[p]] = p;
                String domain = temporal ? (cond.newIds ? "PLANIFIER_LIVRAISON" : "ORGANISER_VOYAGE")
                        : g.pick(List.of("GESTION_STOCK", "COURSES", "CUISINE", "ATELIER"));
                CestScenario s = new CestScenario("CHAIN", domain, temporal ? "GOAL_ARRIVAL_TIME" : "GOAL_COMPUTE", goalSubject);
                for (int p = 0; p < n; p++) s.facts.add(b.logical.get(perm[p]));
                for (int[] f : b.follows) s.follows.add(new int[] { pos[f[0]], pos[f[1]] });
                for (int[] c : crossL) s.cross.add(new int[] { pos[c[0]], pos[c[1]] });
                // ---- trace de référence par l'exécuteur typé (G-9 : s'arrête à la rupture)
                int steps = fam.equals("G-9") ? breakAt : len;
                Set<Integer> chain = new HashSet<>();
                chain.add(pos[base]);
                TypedValue acc = b.logical.get(base).value;
                int accRef = pos[base];
                for (int i = 0; i < steps; i++) {
                    TypedValue res = ArithmeticExecutor.execute(ops.get(i), acc, b.logical.get(mods.get(i)).value);
                    s.gold.add(new GoldStep("ARITHMETIC", ops.get(i), accRef, pos[mods.get(i)], res));
                    chain.add(pos[mods.get(i)]);
                    acc = res;
                    accRef = GoldStep.resultRef(i);
                }
                s.gold.add(new GoldStep("LOOKUP", Operation.NONE, accRef, GoldStep.NULL_REF, null));
                s.answer = acc;
                s.depth = steps;
                return new GoalEpisode(fam, dom, cond, len, breakAt, s, chain);
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("génération impossible : " + cond + " " + dom + " " + fam + " L" + len);
    }

    /**
     * perm[position] = indice logique. Usuel : mélange uniforme. Inédit : arrangements STRUCTURÉS rarement obtenus par mélange (chaîne pertinente
     * inversée en fin de liste, en séquence en fin de liste, inversée en tête, base reléguée en dernière position).
     */
    private static Integer[] order(int n, int base, List<Integer> mods, boolean novel, Gen g) {
        List<Integer> chain = new ArrayList<>();
        chain.add(base);
        chain.addAll(mods);
        List<Integer> rest = new ArrayList<>();
        for (int i = 0; i < n; i++) if (!chain.contains(i)) rest.add(i);
        List<Integer> out = new ArrayList<>();
        if (!novel) {
            for (int i = 0; i < n; i++) out.add(i);
            Collections.shuffle(out, g.r);
            return out.toArray(new Integer[0]);
        }
        Collections.shuffle(rest, g.r);
        List<Integer> rev = new ArrayList<>(chain);
        Collections.reverse(rev);
        switch (g.r.nextInt(4)) {
            case 0 -> { out.addAll(rest); out.addAll(rev); }                       // chaîne inversée, en fin de liste (base en dernier)
            case 1 -> { out.addAll(rest); out.addAll(chain); }                     // chaîne en séquence, en fin de liste
            case 2 -> { out.addAll(rev); out.addAll(rest); }                       // chaîne inversée, en tête
            default -> { List<Integer> all = new ArrayList<>(); for (int i = 0; i < n; i++) all.add(i); all.remove(Integer.valueOf(base)); Collections.shuffle(all, g.r); out.addAll(all); out.add(base); }   // base reléguée en dernier
        }
        return out.toArray(new Integer[0]);
    }

    /** Une cellule : {@code count} épisodes inédits (aucune signature existante, aucun doublon dans la cellule). Vide si non applicable. */
    public static List<GoalEpisode> cell(Cond cond, CestGenerator.Dom dom, String fam, int len, int count, Set<String> taken) { return cell(cond, dom, fam, len, count, taken, BASE_SEED); }

    /** Idem avec une graine de base DIFFÉRENTE (validation structurelle : 9 500 000 ; corpus secondaire : 9 600 000) : mêmes familles, mêmes cellules, épisodes distincts. */
    public static List<GoalEpisode> cell(Cond cond, CestGenerator.Dom dom, String fam, int len, int count, Set<String> taken, long baseSeed) {
        List<GoalEpisode> out = new ArrayList<>();
        if (!applicable(fam, len)) return out;
        Gen g = new Gen(baseSeed + (cellSeed(cond, dom, fam, len) - BASE_SEED));
        Set<String> seen = new HashSet<>();
        for (int i = 0; i < count; i++) {
            GoalEpisode e = null;
            for (int a = 0; a < 500; a++) {
                e = make(cond, dom, fam, len, g, i);
                String sig = signature(e.sc());
                if (!taken.contains(sig) && seen.add(sig)) break;
                e = null;
            }
            if (e == null) throw new IllegalStateException("épisode inédit impossible : " + cellKey(cond, dom, fam, len));
            out.add(e);
        }
        return out;
    }

    /** Tous les jeux, par clé {@link #cellKey}. */
    public static Map<String, List<GoalEpisode>> build(Collection<Cond> conds, int perCell) {
        Set<String> taken = existingSignatures();
        Map<String, List<GoalEpisode>> t = new LinkedHashMap<>();
        for (Cond c : conds) for (CestGenerator.Dom d : DOMS) for (String f : FAMILIES) for (int L = 1; L <= MAX_LEN; L++)
            if (applicable(f, L)) t.put(cellKey(c, d, f, L), cell(c, d, f, L, perCell, taken));
        return t;
    }

    /** Jeu H (familles INÉDITES, STD) : cellules {dom, famille H, longueur}, graine de base {@link #H_BASE_SEED}. */
    public static Map<String, List<GoalEpisode>> buildH(int perCell) {
        Set<String> taken = new HashSet<>(existingSignatures());
        Map<String, List<GoalEpisode>> t = new LinkedHashMap<>();
        for (CestGenerator.Dom d : DOMS) for (String f : FAMILIES_H) for (int L : lengthsH(f)) {
            List<GoalEpisode> l = cell(Cond.STD, d, f, L, perCell, taken, H_BASE_SEED);
            for (GoalEpisode e : l) taken.add(signature(e.sc()));
            t.put(cellKey(Cond.STD, d, f, L), l);
        }
        return t;
    }

    /** Familles et longueurs du corpus STRUCTUREL d'entraînement (D, E) : PHYS, STD, longueurs 1 à 3 ; hors G-1, G-6, G-10 et familles H. */
    public static final List<String> TRAIN_FAMILIES = List.of("G-2a", "G-2b", "G-3", "G-4", "G-5", "G-7", "G-8", "G-9");
    public static final long CORPUS_BASE_SEED = 9_600_000L;

    private static Set<String> heldOut;

    /** Signatures de TOUT ce que le corpus structurel doit exclure : jeux historiques, test G (STD, TOPO, 100 par cellule), validation structurelle, test H. */
    public static synchronized Set<String> heldOutSignatures() {
        if (heldOut != null) return heldOut;
        Set<String> t = new HashSet<>(existingSignatures());
        for (List<GoalEpisode> l : build(List.of(Cond.STD, Cond.TOPO), 100).values()) for (GoalEpisode e : l) t.add(signature(e.sc()));
        for (List<GoalEpisode> l : buildH(100).values()) for (GoalEpisode e : l) t.add(signature(e.sc()));
        for (CestGenerator.Dom d : DOMS) for (String f : List.of("G-2a", "G-2b", "G-3", "G-4", "G-5", "G-6", "G-7", "G-8", "G-9")) for (int L : new int[] { 2, 3 })
            for (GoalEpisode e : cell(Cond.STD, d, f, L, 30, t, 9_500_000L)) t.add(signature(e.sc()));
        heldOut = t;
        return t;
    }

    /** Sessions du corpus structurel pour la graine d'entraînement {@code seed} : {@code n} épisodes PHYS (réparti sur les cellules), distincts du test. */
    public static List<CestSession> structuralSessions(long seed, int n) {
        Set<String> taken = new HashSet<>(heldOutSignatures());
        List<int[]> cells = new ArrayList<>();
        List<String> fams = new ArrayList<>();
        for (String f : TRAIN_FAMILIES) for (int L = 1; L <= 3; L++) if (applicable(f, L)) { fams.add(f); cells.add(new int[] { L }); }
        int per = (n + cells.size() - 1) / cells.size();
        List<CestScenario> all = new ArrayList<>();
        for (int i = 0; i < cells.size(); i++)
            for (GoalEpisode e : cell(Cond.STD, CestGenerator.Dom.PHYS, fams.get(i), cells.get(i)[0], per, taken, CORPUS_BASE_SEED + 1000L * seed)) { all.add(e.sc()); taken.add(signature(e.sc())); }
        Collections.shuffle(all, new Random(77 + seed));
        List<CestSession> out = new ArrayList<>();
        for (int i = 0; i < Math.min(n, all.size()); i++) out.add(CestSession.single(all.get(i)));
        return out;
    }
}
