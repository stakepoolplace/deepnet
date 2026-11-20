package fr.rcrn.evaluation;

import fr.rcrn.attention.ConceptActivation;
import fr.rcrn.concept.*;
import fr.rcrn.evaluation.baseline.*;
import fr.rcrn.graph.*;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.world.*;

import java.util.*;

/** Benchmarks des autres capacités : planification (C/D/A), pertinence contextuelle (C/D), relations, composition, conflits. */
public final class CapabilityBenchmarks {
    private CapabilityBenchmarks() { }

    // ====================================================================== planification
    public static final List<String> PLAN_VARIANTS = List.of("C_RCRN", "D_sans_attention_contextuelle", "A_transformer_sequentiel");
    public static final List<String> PLAN_TESTS = List.of("IID", "COMP", "DEEP", "NEGATION_TAXI");

    public static Map<String, Map<String, Double>> planning(String variant, long seed, int epochs, int trainScenarios) {
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = seed;
        List<PlanningScenario> trainSc = PlanningDataset.scenarios(100 + seed, trainScenarios, ScenarioGenerator.Split.TRAIN);
        List<PlanningScenario> valSc = PlanningDataset.scenarios(200 + seed, 60, ScenarioGenerator.Split.TRAIN);
        List<PlanningDataset.Sample> samples = PlanningDataset.build(trainSc);
        long testSeed = 770_000;
        Map<String, List<PlanningScenario>> tests = new LinkedHashMap<>();
        tests.put("IID", PlanningDataset.scenarios(testSeed + 1, 150, ScenarioGenerator.Split.TRAIN));
        tests.put("COMP", PlanningDataset.scenarios(testSeed + 2, 150, ScenarioGenerator.Split.COMP));
        List<PlanningScenario> deep = new ArrayList<>();
        ScenarioGenerator gd = new ScenarioGenerator(testSeed + 3);
        for (int i = 0; i < 40; i++) deep.add(gd.objects(ScenarioGenerator.Split.DEEP));
        tests.put("DEEP", deep);
        List<PlanningScenario> neg = new ArrayList<>();
        ScenarioGenerator gn = new ScenarioGenerator(testSeed + 4);
        for (int i = 0; i < 100; i++) neg.add(gn.transport(ScenarioGenerator.Split.TRAIN, false));
        tests.put("NEGATION_TAXI", neg);
        checkPlanningNoLeak(trainSc, valSc, tests);

        Map<String, Map<String, Double>> out = new LinkedHashMap<>();
        long t0 = System.currentTimeMillis();
        if (variant.startsWith("A")) {
            PlanningTokens tk = new PlanningTokens();
            long target = new PlanningModel(cfg).parameterCount();
            int bd = 32, bl = 2, bf = 64;
            long best = Long.MAX_VALUE;
            for (int d : new int[] { 32, 40, 48, 56, 64 }) for (int l : new int[] { 2, 3, 4 }) for (int f : new int[] { 64, 128, 192, 256 }) {
                long n = new SequenceTransformer(tk.size(), d, 4, l, f, PlanningTokens.MAX_LEN, 1).ps.count();
                if (Math.abs(n - target) < best) { best = Math.abs(n - target); bd = d; bl = l; bf = f; }
            }
            SequenceTransformer a = new SequenceTransformer(tk.size(), bd, 4, bl, bf, PlanningTokens.MAX_LEN, seed);
            List<ModelTrainer.Sample> ss = new ArrayList<>();
            for (PlanningDataset.Sample s : samples) {
                GroundAction act = new ArrayList<>(s.optimal()).stream().min(Comparator.comparing(GroundAction::toString)).get();
                int[] in = tk.input(s.scenario(), s.state()), ac = tk.action(act);
                int[] full = new int[in.length + ac.length];
                System.arraycopy(in, 0, full, 0, in.length); System.arraycopy(ac, 0, full, in.length, ac.length);
                int from = in.length - 1;
                ss.add(() -> a.lossFrom(full, from));
            }
            java.util.function.BiFunction<PlanningScenario, WorldState, GroundAction> pol = (sc, st) -> {
                List<Integer> gen = a.generate(tk.input(sc, st), 7, tk.id(PlanningTokens.END));
                return tk.decode(gen, sc);
            };
            ModelTrainer.History h = ModelTrainer.train(a.ps, ss, epochs, cfg.batchSize, cfg.lr, cfg.clipNorm, seed,
                    ps -> PlanningMetrics.rollout(valSc, pol).successRate(), 3, null);
            put(out, "meta", "params", (double) a.ps.count());
            put(out, "meta", "trainSeconds", h.millis / 1000.0);
            for (Map.Entry<String, List<PlanningScenario>> e : tests.entrySet()) record(out, e.getKey(), PlanningMetrics.rollout(e.getValue(), pol));
        } else {
            if (variant.startsWith("D")) { cfg.useRelations = false; cfg.useContext = false; }
            PlanningModel pm = new PlanningModel(cfg);
            List<ModelTrainer.Sample> ss = new ArrayList<>();
            for (PlanningDataset.Sample s : samples) ss.add(() -> pm.imitationLoss(s.scenario(), s.state(), s.optimal()));
            java.util.function.BiFunction<PlanningScenario, WorldState, GroundAction> pol = (sc, st) -> sc.actions.get(pm.bestAction(sc, st));
            ModelTrainer.History h = ModelTrainer.train(pm.ps, ss, epochs, cfg.batchSize, cfg.lr, cfg.clipNorm, seed,
                    ps -> PlanningMetrics.rollout(valSc, pol).successRate(), 3, null);
            put(out, "meta", "params", (double) pm.parameterCount());
            put(out, "meta", "trainSeconds", h.millis / 1000.0);
            for (Map.Entry<String, List<PlanningScenario>> e : tests.entrySet()) record(out, e.getKey(), PlanningMetrics.rollout(e.getValue(), pol));
        }
        put(out, "meta", "wallSeconds", (System.currentTimeMillis() - t0) / 1000.0);
        return out;
    }

    private static void record(Map<String, Map<String, Double>> out, String test, PlanningMetrics.Result r) {
        put(out, test, "goal_success_rate", r.successRate());
        put(out, test, "plan_validity_rate", r.validityRate());
        put(out, test, "step_validity", r.stepValidity());
    }

    private static void put(Map<String, Map<String, Double>> m, String a, String b, double v) { m.computeIfAbsent(a, k -> new LinkedHashMap<>()).put(b, v); }

    private static String planSig(PlanningScenario s) { return s.domain + "|" + s.initial.facts() + "|" + s.goal; }

    private static void checkPlanningNoLeak(List<PlanningScenario> train, List<PlanningScenario> val, Map<String, List<PlanningScenario>> tests) {
        Set<String> seen = new HashSet<>();
        for (PlanningScenario s : train) seen.add(planSig(s));
        for (PlanningScenario s : val) seen.add(planSig(s));
        for (Map.Entry<String, List<PlanningScenario>> e : tests.entrySet())
            for (PlanningScenario s : e.getValue())
                if (seen.contains(planSig(s))) throw new IllegalStateException("fuite planification : un scénario de test " + e.getKey() + " est présent à l'entraînement");
    }

    // ============================================================ pertinence contextuelle
    public static Map<String, Double> context(String variant, long seed, int epochs) {
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = seed;
        if (variant.startsWith("D")) { cfg.useRelations = false; cfg.useContext = false; }
        ContextModel cm = new ContextModel(cfg);
        Random rnd = new Random(seed);
        List<String[]> trainCombos = new ArrayList<>();
        for (String v : List.of("VOITURE", "TAXI")) for (String c : ContextWorld.CONTEXTS) trainCombos.add(new String[] { v, c });
        trainCombos.add(new String[] { "BUS", ContextWorld.OUTSIDE });
        List<ModelTrainer.Sample> ss = new ArrayList<>();
        for (int i = 0; i < 600; i++) {
            String[] cb = trainCombos.get(rnd.nextInt(trainCombos.size()));
            List<String> cand = ContextModel.candidates(rnd);
            Set<String> rel = new HashSet<>(ContextWorld.RELEVANT.get(cb[1]));
            ss.add(() -> cm.loss(cb[0], cb[1], cand, rel));
        }
        ModelTrainer.History h = ModelTrainer.train(cm.ps, ss, epochs, 16, cfg.lr, cfg.clipNorm, seed, null, 100, null);
        Map<String, Double> out = new LinkedHashMap<>();
        out.put("params", (double) cm.ps.count());
        out.put("trainSeconds", h.millis / 1000.0);
        Random tr = new Random(990_000 + seed);
        out.put("relevance_seen_combos", relevance(cm, trainCombos, tr));
        List<String[]> unseen = List.of(new String[] { "BUS", ContextWorld.INSIDE }, new String[] { "BUS", ContextWorld.MOVING });
        out.put("relevance_unseen_combos", relevance(cm, unseen, tr));
        out.put("activation_overlap_between_contexts", overlap(cm, tr));
        return out;
    }

    private static double relevance(ContextModel cm, List<String[]> combos, Random rnd) {
        double sum = 0;
        int n = 0;
        for (int i = 0; i < 200; i++) {
            Tape.reset();
            String[] cb = combos.get(i % combos.size());
            List<String> cand = ContextModel.candidates(rnd);
            sum += cm.activate(cb[0], cb[1], cand).precisionAtK(new HashSet<>(ContextWorld.RELEVANT.get(cb[1])));
            n++;
        }
        Tape.reset();
        return sum / n;
    }

    /** Recouvrement (Jaccard) moyen entre les ensembles activés pour des contextes DIFFÉRENTS du même véhicule (0 = totalement distincts). */
    private static double overlap(ContextModel cm, Random rnd) {
        double sum = 0;
        int n = 0;
        for (int i = 0; i < 100; i++) {
            List<String> cand = ContextWorld.allCandidates();
            Collections.shuffle(cand, rnd);
            for (int a = 0; a < 3; a++) for (int b = a + 1; b < 3; b++) {
                Tape.reset();
                Set<String> sa = new HashSet<>(cm.activate("BUS", ContextWorld.CONTEXTS.get(a), cand).topK(5));
                Set<String> sb = new HashSet<>(cm.activate("BUS", ContextWorld.CONTEXTS.get(b), cand).topK(5));
                Set<String> inter = new HashSet<>(sa); inter.retainAll(sb);
                Set<String> uni = new HashSet<>(sa); uni.addAll(sb);
                sum += (double) inter.size() / uni.size();
                n++;
            }
        }
        Tape.reset();
        return sum / n;
    }

    // ====================================== connaissance : composition, relations, conflits
    public static Map<String, Double> knowledge(long seed, int epochs) {
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = seed;
        KnowledgeModel km = new KnowledgeModel(cfg);
        Ontology onto = new Ontology();
        Random rnd = new Random(seed);
        // --- relations : positifs + négatifs (couples sans relation), découpés par hachage tête/queue
        List<Ontology.Triple> posTrain = new ArrayList<>(), posTest = new ArrayList<>();
        for (Ontology.Triple t : onto.triples) (Ontology.heldOut(t) ? posTest : posTrain).add(t);
        List<String> ents = new ArrayList<>(onto.entities());
        List<Ontology.Triple> negTrain = new ArrayList<>(), negTest = new ArrayList<>();
        while (negTrain.size() < posTrain.size() || negTest.size() < posTest.size()) {
            String a = ents.get(rnd.nextInt(ents.size())), b = ents.get(rnd.nextInt(ents.size()));
            if (a.equals(b) || onto.related(a, b)) continue;
            Ontology.Triple t = new Ontology.Triple(a, RelationType.IS_A, b);
            boolean held = Ontology.heldOut(t);
            if (held && negTest.size() < posTest.size()) negTest.add(t);
            else if (!held && negTrain.size() < posTrain.size()) negTrain.add(t);
        }
        // --- composition : faits (sujet, prédicat, objet) ; test = combinaisons jamais vues
        List<List<String>> facts = new ArrayList<>();
        for (int i = 0; i < 4000; i++) {
            String ev = i % 2 == 0 ? WorldVocabulary.TRANSPORT_ROLES.get(rnd.nextInt(8)) : WorldVocabulary.TRANSPORT_ANCHORS.get(rnd.nextInt(3));
            facts.add(i % 2 == 0 ? List.of(ev, WorldVocabulary.HAS_DURATION, WorldVocabulary.dur(1 + rnd.nextInt(8)))
                    : List.of(ev, WorldVocabulary.AT_TIME, WorldVocabulary.hour(rnd.nextInt(24))));
        }
        List<List<String>> factTrain = new ArrayList<>(), factTest = new ArrayList<>();
        for (List<String> f : facts) (Math.floorMod(f.hashCode(), 4) == 0 ? factTest : factTrain).add(f);
        // --- conflits
        List<ConflictData.Pair> pairs = ConflictData.generate(seed + 55, 4000), cTrain = new ArrayList<>(), cTest = new ArrayList<>();
        for (ConflictData.Pair p : pairs) (ConflictData.heldOut(p) ? cTest : cTrain).add(p);

        List<ModelTrainer.Sample> ss = new ArrayList<>();
        for (Ontology.Triple t : posTrain) ss.add(() -> Ops.crossEntropy(km.relationLogits(t.head(), t.tail()), Ontology.classOf(t.rel())));
        for (Ontology.Triple t : negTrain) ss.add(() -> Ops.crossEntropy(km.relationLogits(t.head(), t.tail()), Ontology.NONE));
        for (List<String> f : factTrain.subList(0, Math.min(1500, factTrain.size()))) ss.add(() -> {
            ConceptComposer.Composed c = km.proposition(f);
            return LossFunctions.composition(km.composer, km.encoder, c, f);
        });
        for (ConflictData.Pair p : cTrain.subList(0, Math.min(1500, cTrain.size())))
            ss.add(() -> Ops.bceLogits(km.conflictLogit(km.proposition(p.a()), km.proposition(p.b())), new double[] { p.conflict() ? 1 : 0 }));
        ModelTrainer.History h = ModelTrainer.train(km.ps, ss, epochs, 16, cfg.lr, cfg.clipNorm, seed, null, 100, null);

        Map<String, Double> out = new LinkedHashMap<>();
        out.put("params", (double) km.ps.count());
        out.put("trainSeconds", h.millis / 1000.0);
        int ok = 0, tot = 0, okPos = 0, okNeg = 0;
        for (Ontology.Triple t : posTest) { Tape.reset(); boolean r = km.predictRelation(t.head(), t.tail()) == Ontology.classOf(t.rel()); ok += r ? 1 : 0; okPos += r ? 1 : 0; tot++; }
        for (Ontology.Triple t : negTest) { Tape.reset(); boolean r = km.predictRelation(t.head(), t.tail()) == Ontology.NONE; ok += r ? 1 : 0; okNeg += r ? 1 : 0; tot++; }
        out.put("relation_prediction_accuracy", (double) ok / tot);
        out.put("relation_prediction_positives", (double) okPos / posTest.size());
        out.put("relation_prediction_negatives", (double) okNeg / negTest.size());
        out.put("relation_test_n", (double) tot);
        int cok = 0;
        for (List<String> f : factTest) {
            Tape.reset();
            int[] dec = km.composer.decodeSlots(km.proposition(f).embedding);
            boolean good = true;
            for (int s = 0; s < ConceptComposer.SLOTS; s++) {
                int want = s < f.size() ? km.encoder.index(f.get(s)) : km.encoder.index(ConceptEncoder.EMPTY);
                good &= dec[s] == want;
            }
            if (good) cok++;
        }
        out.put("concept_composition_accuracy", (double) cok / factTest.size());
        out.put("composition_test_n", (double) factTest.size());
        int kok = 0, sok = 0;
        for (ConflictData.Pair p : cTest) {
            Tape.reset();
            if (km.predictConflict(p.a(), p.b()) == p.conflict()) kok++;
            if (symbolicConflict(p) == p.conflict()) sok++;
        }
        Tape.reset();
        out.put("contradiction_detection_accuracy", (double) kok / cTest.size());
        out.put("contradiction_detection_symbolic_validator", (double) sok / cTest.size());
        out.put("contradiction_test_n", (double) cTest.size());
        return out;
    }

    /** Validateur SYMBOLIQUE : construit un graphe avec les deux faits et laisse ConceptGraph détecter la contradiction. */
    public static boolean symbolicConflict(ConflictData.Pair p) {
        ConceptGraph g = new ConceptGraph();
        g.add(fact("P1", p.a()));
        g.add(fact("P2", p.b()));
        Set<String> functional = new HashSet<>(ConflictData.FUNCTIONAL);
        if (!g.detectContradictions(functional).isEmpty()) return true;
        // états exclusifs OUVERT / FERMÉ du même objet
        List<String> a = p.a(), b = p.b();
        return a.size() == 2 && b.size() == 2 && a.get(1).equals(b.get(1))
                && ((a.get(0).equals("OPEN") && b.get(0).equals("CLOSED")) || (a.get(0).equals("CLOSED") && b.get(0).equals("OPEN")));
    }

    private static Concept fact(String id, List<String> f) {
        Concept c = new Concept(id, String.join(" ", f), ConceptType.PROPOSITION, EpistemicStatus.FACT, null);
        c.subject = f.get(0); c.predicate = f.size() == 3 ? f.get(1) : f.get(0);
        c.object = f.get(f.size() - 1);
        if (f.size() == 2 && f.get(0).equals("AT_LOC")) { c.subject = "AGENT"; c.predicate = "AT_LOC"; c.object = f.get(1); }
        if (f.size() == 2 && !f.get(0).equals("AT_LOC")) { c.subject = f.get(1); c.predicate = f.get(0); c.object = "x"; }
        return c;
    }
}
