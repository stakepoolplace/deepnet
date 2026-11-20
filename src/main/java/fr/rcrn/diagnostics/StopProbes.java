package fr.rcrn.diagnostics;

import fr.rcrn.graph.ConceptGraph;
import fr.rcrn.graph.RelationType;
import fr.rcrn.math.TypedValue;
import fr.rcrn.world.cest.*;

import java.util.*;
import java.util.function.BiConsumer;

/**
 * Scénarios CONTREFACTUELS pour la décision CONTINUER / TERMINER. On part d'une chaîne propre de r+1 étapes ; le point de décision est l'étape 1
 * (juste après la première opération : l'accumulateur est le résultat n°1). Il reste alors r modificateurs PERTINENTS (atteignables par AFTER depuis
 * l'accumulateur) ; on ajoute n modificateurs d'un type donné, dont les relations avec l'accumulateur / l'objectif sont maîtrisées. La trace de
 * référence n'est jamais modifiée : CONTINUER est correct ssi r > 0. Les identifiants de faits sont permutés (aucun biais de position).
 * Les relations vers l'accumulateur (résultat, créé pendant l'épisode) sont greffées par le hook {@code CestReasoner.diagOnResult}.
 */
public final class StopProbes {
    private StopProbes() { }

    public enum Kind {
        /** aucun ajout (n ignoré). */
        NONE,
        /** n modificateurs sans aucune relation : non comptés dans « en attente » (pas d'arête AFTER). */
        ISOLATED,
        /** n faits ordinaires (non modificateurs : autre sujet, valeur) sans aucune relation, non consommés. */
        PLAIN,
        /** idem + arête ABOUT depuis l'objectif sur chacun (diagAbout). */
        ISOLATED_ABOUT,
        /** une autre base (autre sujet) + chaîne concurrente de n modificateurs : n en attente, sans lien avec l'objectif ni l'accumulateur. */
        COMPETING,
        /** COMPETING + arête ABOUT depuis l'objectif sur chaque modificateur concurrent. */
        COMPETING_ABOUT,
        /** COMPETING + arête ABOUT sur la base concurrente (sémantiquement ambigu : deux valeurs « à propos » du même objectif). */
        COMPETING_ABOUTBASE,
        /** n modificateurs isolés, chacun relié à l'accumulateur par une relation TRANSVERSALE (CAUSES, non séquentielle). */
        CROSS_ACC,
        /** n modificateurs, chacun SUIT un fait intermédiaire Z, Z étant relié à l'accumulateur par une relation transversale : distance 2, non atteignable par AFTER. */
        DIST2_ACC,
        /** COMPETING + la base concurrente est reliée à l'accumulateur par une relation transversale. */
        COMPETING_CROSS_ACC,
        /** n modificateurs distracteurs qui se suivent deux à deux mutuellement (cycles de S-8). */
        CYCLE
    }

    public static final class Probe {
        public final CestScenario sc;
        public final BiConsumer<ConceptGraph, String> hook;
        public final int decisionStep;
        public final boolean expectContinue;
        /** Nombre de modificateurs en attente au point de décision au sens du résumé structurel d'origine (non consommés avec une arête AFTER sortante). */
        public final int pendingGlobal;
        /** Nombre de modificateurs atteignables depuis l'accumulateur par AFTER (= pertinents). */
        public final int reachable;

        Probe(CestScenario sc, BiConsumer<ConceptGraph, String> hook, int decisionStep, boolean expectContinue, int pendingGlobal, int reachable) {
            this.sc = sc; this.hook = hook; this.decisionStep = decisionStep; this.expectContinue = expectContinue; this.pendingGlobal = pendingGlobal; this.reachable = reachable;
        }
    }

    private static CestFact plain(CestGenerator.Dom dom, String goalSubject, int k, Random r) {
        if (dom == CestGenerator.Dom.PHYS) {
            List<String> subj = new ArrayList<>(CestVocabulary.PHYS_TRAIN.keySet());
            subj.remove(goalSubject);
            String s = subj.get(k % subj.size()), u = CestVocabulary.PHYS_TRAIN.get(s);
            int v = 1 + r.nextInt(30);
            return new CestFact(s, CestVocabulary.HAS_VALUE, CestVocabulary.num(v), CestVocabulary.unitConcept(u), TypedValue.quantity(v, u));
        }
        List<String> ev = new ArrayList<>(CestVocabulary.EVENTS_TRAIN);
        ev.remove(goalSubject);
        String s = ev.get(k % ev.size());
        int h = r.nextInt(24);
        return new CestFact(s, CestVocabulary.AT_TIME, CestVocabulary.num(h), "UNIT_HEURE_ABS", TypedValue.clock(h));
    }

    private static CestFact mod(CestGenerator.Dom dom, CestScenario base, int k, Random r) {
        CestFact t = base.facts.get(base.gold.get(0).b);
        if (dom == CestGenerator.Dom.PHYS) return new CestFact(t.subject, t.predicate, t.valueConcept, t.unitConcept, t.value);
        Set<String> used = new HashSet<>();
        for (CestFact f : base.facts) used.add(f.subject);
        List<String> free = new ArrayList<>(CestVocabulary.ROLES_TRAIN);
        free.removeAll(used);
        String role = free.isEmpty() ? CestVocabulary.ROLES_TRAIN.get(r.nextInt(CestVocabulary.ROLES_TRAIN.size())) : free.get(r.nextInt(free.size()));
        return new CestFact(role, t.predicate, t.valueConcept, t.unitConcept, t.value);
    }

    /** r = modificateurs pertinents restant au point de décision (chaîne de r+1 étapes) ; n = nombre d'éléments ajoutés du type donné. */
    public static Probe build(CestGenerator.Dom dom, int r, Kind kind, int n, long seed) {
        CestGenerator gen = new CestGenerator(seed);
        CestScenario base = gen.chainFamily(CestGenerator.ChainSpec.clean(dom, r + 1));
        Random rnd = new Random(seed * 1_000_003L + kind.ordinal() * 101L + n);
        List<CestFact> facts = new ArrayList<>(base.facts);
        List<int[]> follows = new ArrayList<>(), cross = new ArrayList<>();
        for (int[] f : base.follows) follows.add(f.clone());
        for (int[] f : base.cross) cross.add(f.clone());
        Set<Integer> about = new HashSet<>();
        List<Integer> accEdgeFrom = new ArrayList<>();                 // faits reliés à l'accumulateur par une relation transversale
        int pending = r, nn = kind == Kind.NONE ? 0 : n;
        int plainCount = 0;
        switch (kind) {
            case NONE -> { }
            case PLAIN -> { for (int i = 0; i < nn; i++) facts.add(plain(dom, base.goalSubject, plainCount++, rnd)); }
            case ISOLATED, ISOLATED_ABOUT, CROSS_ACC -> {
                for (int i = 0; i < nn; i++) {
                    facts.add(mod(dom, base, i, rnd));
                    int x = facts.size() - 1;
                    if (kind == Kind.ISOLATED_ABOUT) about.add(x);
                    if (kind == Kind.CROSS_ACC) accEdgeFrom.add(x);
                }
            }
            case COMPETING, COMPETING_ABOUT, COMPETING_ABOUTBASE, COMPETING_CROSS_ACC -> {
                if (nn > 0) {
                    facts.add(plain(dom, base.goalSubject, plainCount++, rnd));
                    int prev = facts.size() - 1, b2 = prev;
                    if (kind == Kind.COMPETING_ABOUTBASE) about.add(b2);
                    if (kind == Kind.COMPETING_CROSS_ACC) accEdgeFrom.add(b2);
                    for (int i = 0; i < nn; i++) {
                        facts.add(mod(dom, base, i, rnd));
                        int x = facts.size() - 1;
                        follows.add(new int[] { x, prev });
                        prev = x;
                        if (kind == Kind.COMPETING_ABOUT) about.add(x);
                        pending++;
                    }
                }
            }
            case DIST2_ACC -> {
                for (int i = 0; i < nn; i++) {
                    facts.add(plain(dom, base.goalSubject, plainCount++, rnd));
                    int z = facts.size() - 1;
                    facts.add(mod(dom, base, i, rnd));
                    int x = facts.size() - 1;
                    follows.add(new int[] { x, z });
                    accEdgeFrom.add(z);
                    pending++;
                }
            }
            case CYCLE -> {
                for (int i = 0; i < nn; i++) facts.add(mod(dom, base, i, rnd));
                int first = base.facts.size();
                for (int i = 0; i + 1 < nn; i += 2) {
                    int a = first + i, b = first + i + 1;
                    follows.add(new int[] { a, b });
                    follows.add(new int[] { b, a });
                    pending += 2;
                }
            }
        }
        int total = facts.size();
        Integer[] perm = new Integer[total];
        for (int i = 0; i < total; i++) perm[i] = i;
        Collections.shuffle(Arrays.asList(perm), rnd);
        int[] pos = new int[total];
        for (int p = 0; p < total; p++) pos[perm[p]] = p;
        CestScenario s = new CestScenario(base.family, base.domain, base.goalConcept, base.goalSubject);
        for (int p = 0; p < total; p++) s.facts.add(facts.get(perm[p]));
        for (int[] f : follows) s.follows.add(new int[] { pos[f[0]], pos[f[1]] });
        for (int[] c : cross) s.cross.add(new int[] { pos[c[0]], pos[c[1]] });
        for (int a : about) s.diagAbout.add(pos[a]);
        for (GoldStep g : base.gold) s.gold.add(new GoldStep(g.skill, g.op, g.a >= 0 ? pos[g.a] : g.a, g.b >= 0 ? pos[g.b] : g.b, g.result));
        s.answer = base.answer;
        s.depth = base.depth;
        List<String> from = new ArrayList<>();
        for (int x : accEdgeFrom) from.add("F" + pos[x]);
        BiConsumer<ConceptGraph, String> hook = from.isEmpty() ? null : (g, acc) -> { for (String f : from) if (g.contains(f) && !g.hasRelation(f, acc, RelationType.CAUSES)) g.relate(f, acc, RelationType.CAUSES); };
        return new Probe(s, hook, 1, r > 0, pending, r);
    }
}
