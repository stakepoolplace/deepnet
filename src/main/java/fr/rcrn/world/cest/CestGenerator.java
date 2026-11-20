package fr.rcrn.world.cest;

import fr.rcrn.math.*;

import java.util.*;

/**
 * Générateur des familles d'épisodes CEST. Les mots (OP_*, REL_*, BEFORE_BY...) ont un sens connu du GÉNÉRATEUR
 * (vérité de terrain), jamais du réseau : celui-ci doit l'apprendre.
 */
public final class CestGenerator {
    public enum Surface { TRAIN, NEW }

    private final Random r;

    public CestGenerator(long seed) { this.r = new Random(seed); }

    // ------------------------------------------------------------------ utilitaires
    private int rnd(int lo, int hi) { return lo + r.nextInt(hi - lo + 1); }
    private <T> T pick(List<T> l) { return l.get(r.nextInt(l.size())); }

    private static String skillOf(Operation op) {
        return switch (op) { case ADD, SUB, MUL -> "ARITHMETIC"; case CMP -> "COMPARISON"; case CONV -> "CONVERSION"; default -> "LOOKUP"; };
    }

    private static CestFact fact(String subject, String predicate, TypedValue v, String unitConceptOverride) {
        String unit = unitConceptOverride != null ? unitConceptOverride : CestVocabulary.unitConcept(v.unit());
        return new CestFact(subject, predicate, CestVocabulary.num(v.number()), unit, v);
    }

    private Map<String, String> phys(Surface s) { return s == Surface.TRAIN ? CestVocabulary.PHYS_TRAIN : CestVocabulary.PHYS_NEW; }

    private List<String> physDomains() { return List.of("GESTION_STOCK", "COURSES", "CUISINE", "ATELIER"); }

    /**
     * Construit un épisode « chaîne » : fait de base, modificateurs successifs (chacun avec son opération), distracteurs.
     * La trace de référence applique les opérations dans l'ordre de la chaîne avec l'exécuteur.
     */
    private CestScenario chain(String family, String domain, String goal, CestFact base, List<CestFact> mods, List<Operation> ops,
                               List<CestFact> distractors, boolean shuffleFacts) {
        List<CestFact> logical = new ArrayList<>();
        logical.add(base);
        logical.addAll(mods);
        logical.addAll(distractors);
        int n = logical.size();
        Integer[] perm = new Integer[n];
        for (int i = 0; i < n; i++) perm[i] = i;
        if (shuffleFacts) Collections.shuffle(Arrays.asList(perm), r);   // perm[position] = indice logique
        int[] pos = new int[n];                                          // indice logique -> position dans la liste de faits
        for (int p = 0; p < n; p++) pos[perm[p]] = p;
        CestScenario s = new CestScenario(family, domain, goal, base.subject);
        for (int p = 0; p < n; p++) s.facts.add(logical.get(perm[p]));
        for (int i = 0; i < mods.size(); i++) s.follows.add(new int[] { pos[1 + i], pos[i] });
        TypedValue acc = base.value;
        int accRef = pos[0], k = 0;
        for (int i = 0; i < mods.size(); i++) {
            TypedValue res = ArithmeticExecutor.execute(ops.get(i), acc, mods.get(i).value);
            s.gold.add(new GoldStep(skillOf(ops.get(i)), ops.get(i), accRef, pos[1 + i], res));
            acc = res;
            accRef = GoldStep.resultRef(k++);
        }
        s.gold.add(new GoldStep("LOOKUP", Operation.NONE, accRef, GoldStep.NULL_REF, null));
        s.answer = acc;
        s.depth = mods.size();
        return s;
    }

    private List<CestFact> physDistractors(Surface sf, String exclude) {
        List<CestFact> out = new ArrayList<>();
        List<String> subs = new ArrayList<>(phys(sf).keySet());
        subs.remove(exclude);
        Collections.shuffle(subs, r);
        int n = r.nextInt(3);
        for (int i = 0; i < n && i < subs.size(); i++) {
            String u = phys(sf).get(subs.get(i));
            out.add(fact(subs.get(i), CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(1, 30), u), null));
        }
        return out;
    }

    // ----------------------------------------------------------------- familles
    /** Calcul explicite : « base, puis un opérateur explicite (OP_ADD / OP_SUB / OP_MUL / OP_CMP) et une valeur ». */
    public CestScenario explicit(Surface sf) {
        for (int attempt = 0; attempt < 1000; attempt++) {
            try {
                String subj = pick(new ArrayList<>(phys(sf).keySet()));
                String unit = phys(sf).get(subj);
                Operation op = pick(List.of(Operation.ADD, Operation.SUB, Operation.MUL, Operation.CMP));
                String word = switch (op) { case ADD -> "OP_ADD"; case SUB -> "OP_SUB"; case MUL -> "OP_MUL"; default -> "OP_CMP"; };
                CestFact base = fact(subj, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(3, 30), unit), null);
                TypedValue mv = op == Operation.MUL ? TypedValue.number(rnd(2, 5)) : TypedValue.quantity(rnd(1, 20), unit);
                CestFact mod = fact(CestVocabulary.EXPR, word, mv, null);
                CestScenario s = chain("EXPLICIT", pick(physDomains()), op == Operation.CMP ? "GOAL_COMPARE" : "GOAL_COMPUTE", base, List.of(mod), List.of(op),
                        physDistractors(sf, subj), true);
                return s;
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("explicit : génération impossible");
    }

    /** Calcul implicite sur quantités : l'opération est portée par un mot de relation (REL_PLUS, TAKEN_AWAY, ...). */
    public CestScenario implicitPhys(Surface sf) {
        for (int attempt = 0; attempt < 1000; attempt++) {
            try {
                String subj = pick(new ArrayList<>(phys(sf).keySet()));
                String unit = phys(sf).get(subj);
                String word = pick(List.of("REL_PLUS", "REL_MINUS", "REL_TIMES", "TAKEN_AWAY", "ADDED_TO"));
                Operation op = CestVocabulary.WORD_OP.get(word);
                CestFact base = fact(subj, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(3, 30), unit), null);
                TypedValue mv = op == Operation.MUL ? TypedValue.number(rnd(2, 5)) : TypedValue.quantity(rnd(1, 20), unit);
                CestFact mod = fact(CestVocabulary.AJUST, word, mv, null);
                return chain("IMPLICIT_PHYS", pick(physDomains()), "GOAL_COMPUTE", base, List.of(mod), List.of(op), physDistractors(sf, subj), true);
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("implicitPhys : génération impossible");
    }

    /** Calcul explicite ou implicite sur quantités AVEC un fait « modificateur » distracteur : même forme qu'un modificateur (mot de relation, valeur) mais SANS lien de séquence avec la chaîne. */
    public CestScenario physWithModifierDistractor(Surface sf, boolean explicitWords) {
        for (int attempt = 0; attempt < 1000; attempt++) {
            try {
                String subj = pick(new ArrayList<>(phys(sf).keySet()));
                String unit = phys(sf).get(subj);
                List<String> words = explicitWords ? List.of("OP_ADD", "OP_SUB") : List.of("REL_PLUS", "REL_MINUS", "TAKEN_AWAY", "ADDED_TO");
                String word = pick(words);
                Operation op = CestVocabulary.WORD_OP.get(word);
                String subject = explicitWords ? CestVocabulary.EXPR : CestVocabulary.AJUST;
                CestFact base = fact(subj, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(3, 30), unit), null);
                CestFact mod = fact(subject, word, TypedValue.quantity(rnd(1, 20), unit), null);
                String dword = pick(words);
                CestFact distractor = fact(subject, dword, TypedValue.quantity(rnd(1, 20), unit), null);   // même forme, hors chaîne
                List<CestFact> dist = new ArrayList<>(physDistractors(sf, subj));
                dist.add(distractor);
                return chain(explicitWords ? "EXPLICIT" : "IMPLICIT_PHYS", pick(physDomains()), "GOAL_COMPUTE", base, List.of(mod), List.of(op), dist, true);
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("physWithModifierDistractor : génération impossible");
    }

    /** Calcul implicite temporel : « décollage à 11H, arriver 2H avant, trajet de 2H... ». */
    public CestScenario implicitTemp(Surface sf, int chainLen, boolean mixedOps, boolean useRelWords) {
        List<String> events = sf == Surface.TRAIN ? CestVocabulary.EVENTS_TRAIN : CestVocabulary.EVENTS_NEW;
        List<String> roles = sf == Surface.TRAIN ? CestVocabulary.ROLES_TRAIN : CestVocabulary.ROLES_NEW;
        String domain = sf == Surface.TRAIN ? "ORGANISER_VOYAGE" : "PLANIFIER_LIVRAISON";
        for (int attempt = 0; attempt < 2000; attempt++) {
            try {
                String ev = pick(events);
                boolean back = r.nextBoolean();
                CestFact base = fact(ev, CestVocabulary.AT_TIME, TypedValue.clock(back ? rnd(9, 23) : rnd(0, 12)), null);
                List<String> rs = new ArrayList<>(roles);
                Collections.shuffle(rs, r);
                List<CestFact> mods = new ArrayList<>();
                List<Operation> ops = new ArrayList<>();
                for (int i = 0; i < chainLen; i++) {
                    boolean sub = mixedOps ? r.nextBoolean() : back;
                    String word = useRelWords ? (sub ? "REL_MINUS" : "REL_PLUS") : (sub ? "BEFORE_BY" : "AFTER_BY");
                    mods.add(fact(rs.get(i), word, TypedValue.duration(rnd(1, 4), "HEURES"), null));
                    ops.add(sub ? Operation.SUB : Operation.ADD);
                }
                List<CestFact> distr = new ArrayList<>();
                int nd = r.nextInt(3);
                List<String> evs = new ArrayList<>(events);
                evs.remove(ev);
                if (nd >= 1 && !evs.isEmpty()) distr.add(fact(pick(evs), CestVocabulary.AT_TIME, TypedValue.clock(rnd(0, 23)), null));
                if (nd >= 2) distr.add(fact(rs.get(chainLen), sf == Surface.TRAIN ? "AFTER_BY" : "AFTER_BY", TypedValue.duration(rnd(1, 4), "HEURES"), null));
                return chain("IMPLICIT_TEMP", domain, "GOAL_ARRIVAL_TIME", base, mods, ops, distr, true);
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("implicitTemp : génération impossible");
    }

    /** Contextes imbriqués : conversion d'unité (minutes -> heures) PUIS soustractions. */
    public CestScenario nested(Surface sf) {
        List<String> events = sf == Surface.TRAIN ? CestVocabulary.EVENTS_TRAIN : CestVocabulary.EVENTS_NEW;
        List<String> roles = sf == Surface.TRAIN ? CestVocabulary.ROLES_TRAIN : CestVocabulary.ROLES_NEW;
        String domain = sf == Surface.TRAIN ? "ORGANISER_VOYAGE" : "PLANIFIER_LIVRAISON";
        for (int attempt = 0; attempt < 2000; attempt++) {
            try {
                String ev = pick(events);
                int k = rnd(1, 3), d = rnd(1, 3);
                CestFact base = fact(ev, CestVocabulary.AT_TIME, TypedValue.clock(rnd(k + d, 23)), null);
                List<String> rs = new ArrayList<>(roles);
                Collections.shuffle(rs, r);
                CestFact minutes = fact(rs.get(0), "BEFORE_BY", TypedValue.duration(60 * k, "MINUTES"), null);
                CestFact hours = fact(rs.get(1), "BEFORE_BY", TypedValue.duration(d, "HEURES"), null);
                boolean minutesFirst = r.nextBoolean();
                List<CestFact> mods = minutesFirst ? List.of(minutes, hours) : List.of(hours, minutes);
                // faits logiques : base, mods..., puis distracteur éventuel
                List<CestFact> logical = new ArrayList<>(List.of(base));
                logical.addAll(mods);
                if (r.nextBoolean()) logical.add(fact(rs.get(2), "AFTER_BY", TypedValue.duration(rnd(1, 4), "HEURES"), null));
                Integer[] perm = new Integer[logical.size()];
                for (int i = 0; i < perm.length; i++) perm[i] = i;
                Collections.shuffle(Arrays.asList(perm), r);
                int[] pos = new int[perm.length];
                for (int p = 0; p < perm.length; p++) pos[perm[p]] = p;
                CestScenario s = new CestScenario("NESTED", domain, "GOAL_ARRIVAL_TIME", ev);
                for (int p = 0; p < perm.length; p++) s.facts.add(logical.get(perm[p]));
                s.follows.add(new int[] { pos[1], pos[0] });
                s.follows.add(new int[] { pos[2], pos[1] });
                int minIdx = pos[minutesFirst ? 1 : 2];
                TypedValue conv = ArithmeticExecutor.execute(Operation.CONV, minutes.value, null);
                s.gold.add(new GoldStep("CONVERSION", Operation.CONV, minIdx, GoldStep.NULL_REF, conv));
                TypedValue acc = base.value;
                int accRef = pos[0], res = 1;
                for (int i = 0; i < 2; i++) {
                    boolean isMin = (i == 0) == minutesFirst;
                    TypedValue mv = isMin ? conv : hours.value;
                    int bRef = isMin ? GoldStep.resultRef(0) : pos[1 + i];
                    TypedValue out = ArithmeticExecutor.execute(Operation.SUB, acc, mv);
                    s.gold.add(new GoldStep("ARITHMETIC", Operation.SUB, accRef, bRef, out));
                    acc = out;
                    accRef = GoldStep.resultRef(res++);
                }
                s.gold.add(new GoldStep("LOOKUP", Operation.NONE, accRef, GoldStep.NULL_REF, null));
                s.answer = acc;
                s.depth = 3;
                return s;
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("nested : génération impossible");
    }

    /** Nombres sans calcul : « le bus 42 arrive au quai 3 » -> recherche, aucune opération. */
    public CestScenario noCompute(Surface sf) {
        int n = rnd(2, 3);
        List<String> vs = new ArrayList<>(CestVocabulary.VEHICLES);
        Collections.shuffle(vs, r);
        List<String> ps = new ArrayList<>(CestVocabulary.PLACES);
        Collections.shuffle(ps, r);
        boolean locate = r.nextBoolean();
        int target = r.nextInt(n);
        CestScenario s = new CestScenario("NO_COMPUTE", "GESTION_STATION", locate ? "GOAL_LOCATE" : "GOAL_IDENTIFY", vs.get(target));
        List<CestFact> fs = new ArrayList<>();
        int answerLogical = -1;
        for (int i = 0; i < n; i++) {
            fs.add(fact(vs.get(i), CestVocabulary.HAS_ID, TypedValue.identifier(rnd(1, 99)), null));
            if (i == target && !locate) answerLogical = fs.size() - 1;
            fs.add(fact(vs.get(i), CestVocabulary.ARRIVES_AT, TypedValue.identifier(rnd(1, 20)), ps.get(i)));
            if (i == target && locate) answerLogical = fs.size() - 1;
        }
        Integer[] perm = new Integer[fs.size()];
        for (int i = 0; i < perm.length; i++) perm[i] = i;
        Collections.shuffle(Arrays.asList(perm), r);
        int[] pos = new int[perm.length];
        for (int p = 0; p < perm.length; p++) { s.facts.add(fs.get(perm[p])); pos[perm[p]] = p; }
        s.answerFact = pos[answerLogical];
        s.gold.add(new GoldStep("LOOKUP", Operation.NONE, s.answerFact, GoldStep.NULL_REF, null));
        return s;
    }

    /**
     * Contrôle négatif : MÊMES faits qu'un épisode de calcul mais un objectif de simple lecture (GOAL_IDENTIFY) :
     * la présence de nombres ne doit pas suffire à déclencher un calcul.
     */
    public CestScenario control(CestScenario basis) {
        CestScenario s = new CestScenario("CONTROL", basis.domain, "GOAL_IDENTIFY", basis.goalSubject);
        s.facts.addAll(basis.facts);
        s.follows.addAll(basis.follows);
        int baseIdx = basis.gold.get(0).a;
        s.answerFact = baseIdx;
        s.gold.add(new GoldStep("LOOKUP", Operation.NONE, baseIdx, GoldStep.NULL_REF, null));
        return s;
    }

    /** Configuration relationnelle inédite : chaînes de 2 à 3 opérations MIXTES (ADD/SUB/MUL) sur des quantités. */
    public CestScenario compositionalPhys(int chainLen) {
        for (int attempt = 0; attempt < 5000; attempt++) {
            try {
                String subj = pick(new ArrayList<>(CestVocabulary.PHYS_TRAIN.keySet()));
                String unit = CestVocabulary.PHYS_TRAIN.get(subj);
                CestFact base = fact(subj, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(5, 25), unit), null);
                List<CestFact> mods = new ArrayList<>();
                List<Operation> ops = new ArrayList<>();
                Set<Operation> kinds = new HashSet<>();
                List<String> mw = new ArrayList<>(List.of("REL_PLUS", "REL_MINUS", "REL_TIMES", "TAKEN_AWAY", "ADDED_TO"));
                for (int i = 0; i < chainLen; i++) {
                    String w = pick(mw);
                    Operation op = CestVocabulary.WORD_OP.get(w);
                    kinds.add(op);
                    TypedValue mv = op == Operation.MUL ? TypedValue.number(rnd(2, 3)) : TypedValue.quantity(rnd(1, 10), unit);
                    mods.add(fact(CestVocabulary.AJUST, w, mv, null));
                    ops.add(op);
                }
                if (kinds.size() < 2) continue;                       // chaînes réellement mixtes
                return chain("COMPOSITIONAL", pick(physDomains()), "GOAL_COMPUTE", base, mods, ops, physDistractors(Surface.TRAIN, subj), true);
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("compositionalPhys : génération impossible");
    }

    /**
     * Session de CONVENTION : le mot REL_AMBIG signifie ADD ou SUB selon la session. L'épisode de démonstration donne
     * l'opérateur explicite ; les épisodes de test ne le donnent pas : seule une mémoire de la démonstration lève l'ambiguïté.
     */
    public CestSession convention(Surface sf, boolean temporal, int testEpisodes) {
        Operation conv = r.nextBoolean() ? Operation.ADD : Operation.SUB;
        CestSession sess = new CestSession("CONVENTION");
        sess.episodes.add(conventionEpisode(sf, temporal, conv, true));
        for (int i = 0; i < testEpisodes; i++) sess.episodes.add(conventionEpisode(sf, temporal, conv, false));
        return sess;
    }

    private CestScenario conventionEpisode(Surface sf, boolean temporal, Operation conv, boolean demo) {
        for (int attempt = 0; attempt < 2000; attempt++) {
            try {
                CestFact base, mod;
                String domain, goal;
                if (temporal) {
                    List<String> events = sf == Surface.TRAIN ? CestVocabulary.EVENTS_TRAIN : CestVocabulary.EVENTS_NEW;
                    List<String> roles = sf == Surface.TRAIN ? CestVocabulary.ROLES_TRAIN : CestVocabulary.ROLES_NEW;
                    // plage identique pour ADD et SUB : la valeur ne doit JAMAIS trahir la convention de la session
                    int h = rnd(6, 18);
                    base = fact(pick(events), CestVocabulary.AT_TIME, TypedValue.clock(h), null);
                    mod = fact(pick(roles), "REL_AMBIG", TypedValue.duration(rnd(1, 4), "HEURES"), null);
                    domain = sf == Surface.TRAIN ? "ORGANISER_VOYAGE" : "PLANIFIER_LIVRAISON";
                    goal = "GOAL_ARRIVAL_TIME";
                } else {
                    String subj = pick(new ArrayList<>(phys(sf).keySet()));
                    String unit = phys(sf).get(subj);
                    base = fact(subj, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(10, 30), unit), null);
                    mod = fact(CestVocabulary.AJUST, "REL_AMBIG", TypedValue.quantity(rnd(1, 9), unit), null);
                    domain = pick(physDomains());
                    goal = "GOAL_COMPUTE";
                }
                List<CestFact> distr = new ArrayList<>();
                if (demo) distr.add(new CestFact(CestVocabulary.EXPR, CestVocabulary.HAS_OPERATOR, conv == Operation.ADD ? "OP_ADD" : "OP_SUB", "UNIT_NONE", null));
                else if (!temporal) distr.addAll(physDistractors(sf, base.subject));
                CestScenario s = chain(demo ? "CONV_DEMO" : "CONV_TEST", domain, goal, base, List.of(mod), List.of(conv), distr, true);
                s.conventionOp = conv;
                s.explicitOperatorGiven = demo;
                return s;
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("convention : génération impossible");
    }

    // =============================================================================================== protocole récursif (longueurs, distracteurs, branches)
    public enum Dom { PHYS, TEMP_REL, TEMP_NATIVE }

    /**
     * Spécification d'une famille de chaînes : longueur de la chaîne PERTINENTE (celle de l'objectif), modificateurs distracteurs (même forme,
     * sans lien de séquence), faits sans rapport, chaîne CONCURRENTE (autre base, longueur competingLen ; 0 = aucune), relations transversales,
     * cycles de séquence entre faits distracteurs. Opérations ADD/SUB mélangées. Aucun traitement par longueur dans le modèle.
     */
    public record ChainSpec(Dom dom, int length, int distractorMods, int unrelatedFacts, int competingLen, int cross, boolean cyclic) {
        public static ChainSpec clean(Dom dom, int length) { return new ChainSpec(dom, length, 0, 0, 0, 0, false); }
    }

    private String relWord(Dom dom, boolean sub) {
        return switch (dom) {
            case PHYS -> sub ? pick(List.of("REL_MINUS", "TAKEN_AWAY")) : pick(List.of("REL_PLUS", "ADDED_TO"));
            case TEMP_REL -> sub ? "REL_MINUS" : "REL_PLUS";
            case TEMP_NATIVE -> sub ? "BEFORE_BY" : "AFTER_BY";
        };
    }

    public CestScenario chainFamily(ChainSpec sp) {
        boolean temporal = sp.dom() != Dom.PHYS;
        for (int attempt = 0; attempt < 20000; attempt++) {
            try {
                List<CestFact> logical = new ArrayList<>();
                List<int[]> follows = new ArrayList<>();                       // sur indices logiques : {suivant, précédent}
                List<String> roles = new ArrayList<>(CestVocabulary.ROLES_TRAIN);
                List<String> events = new ArrayList<>(CestVocabulary.EVENTS_TRAIN);
                List<String> subjects = new ArrayList<>(CestVocabulary.PHYS_TRAIN.keySet());
                Collections.shuffle(events, r);
                Collections.shuffle(subjects, r);
                String goalSubject, unit = null, domain, goal;
                CestFact base;
                if (temporal) {
                    goalSubject = events.get(0);
                    base = fact(goalSubject, CestVocabulary.AT_TIME, TypedValue.clock(rnd(8, 16)), null);
                    domain = "ORGANISER_VOYAGE"; goal = "GOAL_ARRIVAL_TIME";
                } else {
                    goalSubject = subjects.get(0);
                    unit = CestVocabulary.PHYS_TRAIN.get(goalSubject);
                    base = fact(goalSubject, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(15, 30), unit), null);
                    domain = pick(physDomains()); goal = "GOAL_COMPUTE";
                }
                logical.add(base);
                List<Operation> ops = new ArrayList<>();
                int prev = 0;
                for (int i = 0; i < sp.length(); i++) {
                    boolean sub = r.nextBoolean();
                    ops.add(sub ? Operation.SUB : Operation.ADD);
                    logical.add(modifier(sp.dom(), sub, unit, roles));
                    follows.add(new int[] { logical.size() - 1, prev });
                    prev = logical.size() - 1;
                }
                for (int i = 0; i < sp.distractorMods(); i++) logical.add(modifier(sp.dom(), r.nextBoolean(), unit, roles));       // hors chaîne
                for (int i = 0; i < sp.unrelatedFacts(); i++) {
                    if (temporal) logical.add(fact(events.get(1 + i % 2), CestVocabulary.AT_TIME, TypedValue.clock(rnd(0, 23)), null));
                    else { String o = subjects.get(1 + i % (subjects.size() - 1)); logical.add(fact(o, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(1, 30), CestVocabulary.PHYS_TRAIN.get(o)), null)); }
                }
                if (sp.competingLen() > 0) {                                        // autre chaîne, autre base, sans lien avec l'objectif
                    CestFact b2;
                    String u2 = null;
                    if (temporal) b2 = fact(events.get(1), CestVocabulary.AT_TIME, TypedValue.clock(rnd(8, 16)), null);
                    else { String o = subjects.get(1); u2 = CestVocabulary.PHYS_TRAIN.get(o); b2 = fact(o, CestVocabulary.HAS_VALUE, TypedValue.quantity(rnd(15, 30), u2), null); }
                    logical.add(b2);
                    int p2 = logical.size() - 1;
                    for (int i = 0; i < sp.competingLen(); i++) {
                        logical.add(modifier(sp.dom(), r.nextBoolean(), u2, roles));
                        follows.add(new int[] { logical.size() - 1, p2 });
                        p2 = logical.size() - 1;
                    }
                }
                if (sp.cyclic()) {                                                  // deux modificateurs distracteurs qui se « suivent » mutuellement
                    logical.add(modifier(sp.dom(), r.nextBoolean(), unit, roles));
                    logical.add(modifier(sp.dom(), r.nextBoolean(), unit, roles));
                    int a = logical.size() - 2, b = logical.size() - 1;
                    follows.add(new int[] { a, b });
                    follows.add(new int[] { b, a });
                }
                int n = logical.size();
                List<int[]> crossL = new ArrayList<>();
                for (int k = 0; k < sp.cross() && n >= 4; k++) {
                    int i = r.nextInt(n), j = r.nextInt(n);
                    if (i == j) continue;
                    boolean consecutive = false;
                    for (int[] f : follows) if ((f[0] == i && f[1] == j) || (f[0] == j && f[1] == i)) consecutive = true;
                    if (!consecutive) crossL.add(new int[] { i, j });
                }
                Integer[] perm = new Integer[n];
                for (int i = 0; i < n; i++) perm[i] = i;
                Collections.shuffle(Arrays.asList(perm), r);
                int[] pos = new int[n];
                for (int p = 0; p < n; p++) pos[perm[p]] = p;
                CestScenario s = new CestScenario("CHAIN", domain, goal, goalSubject);
                for (int p = 0; p < n; p++) s.facts.add(logical.get(perm[p]));
                for (int[] f : follows) s.follows.add(new int[] { pos[f[0]], pos[f[1]] });
                for (int[] c : crossL) s.cross.add(new int[] { pos[c[0]], pos[c[1]] });
                TypedValue acc = base.value;
                int accRef = pos[0], k = 0;
                for (int i = 0; i < sp.length(); i++) {
                    TypedValue res = ArithmeticExecutor.execute(ops.get(i), acc, logical.get(1 + i).value);
                    s.gold.add(new GoldStep("ARITHMETIC", ops.get(i), accRef, pos[1 + i], res));
                    acc = res;
                    accRef = GoldStep.resultRef(k++);
                }
                s.gold.add(new GoldStep("LOOKUP", Operation.NONE, accRef, GoldStep.NULL_REF, null));
                s.answer = acc;
                s.depth = sp.length();
                return s;
            } catch (IncompatibleOperandsException e) { /* nouvel essai */ }
        }
        throw new IllegalStateException("chainFamily : génération impossible " + sp);
    }

    private CestFact modifier(Dom dom, boolean sub, String unit, List<String> roles) {
        String word = relWord(dom, sub);
        if (dom == Dom.PHYS) return fact(CestVocabulary.AJUST, word, TypedValue.quantity(rnd(1, 5), unit), null);
        return fact(pick(roles), word, TypedValue.duration(rnd(1, 2), "HEURES"), null);
    }

    /** Épisode de démonstration d'une session de convention avec une convention IMPOSÉE (condition « contenu modifié » de la mémoire). */
    public CestScenario conventionDemo(Surface sf, boolean temporal, Operation conv) { return conventionEpisode(sf, temporal, conv, true); }
}
