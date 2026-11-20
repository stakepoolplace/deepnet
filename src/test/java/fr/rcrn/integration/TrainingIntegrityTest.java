package fr.rcrn.integration;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.*;
import fr.rcrn.evaluation.*;
import fr.rcrn.graph.ConceptGraph;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.RecursiveReasoner;
import fr.rcrn.world.*;

import java.io.File;
import java.nio.file.Files;
import java.util.*;

import org.junit.jupiter.api.Test;

/** TESTS 13, 14 et 15 du cahier des charges : gradients, sérialisation, robustesse. */
public class TrainingIntegrityTest {

    private static TemporalScenario scenario(int depth, long seed) {
        return new TemporalScenarioGenerator(seed).generate(depth, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenario.Direction.BACKWARD,
                TemporalScenarioGenerator.PairPolicy.ONLY_SEEN);
    }

    /** TEST 13 — Tous les paramètres des modules concernés reçoivent des gradients non nuls et finis. */
    @Test
    public void test13_gradientsReachEveryModule() {
        RcrnConfig cfg = new RcrnConfig();
        cfg.seed = 13;
        RcrnModel m = new RcrnModel(cfg);
        m.ps.zeroGrad();
        RecursiveReasoner rr = new RecursiveReasoner(m);
        for (int i = 0; i < 40; i++) {          // un lot varié : profondeurs 1-3, directions, distracteurs
            Tape.reset();
            TemporalScenario s = new TemporalScenarioGenerator(1000 + i).generate(1 + i % 3, WorldVocabulary.DOMAIN_TRANSPORT,
                    i % 2 == 0 ? TemporalScenario.Direction.BACKWARD : TemporalScenario.Direction.FORWARD, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN);
            Tape.backward(rr.run(s, true).loss);
        }
        assertTrue(m.ps.allFinite(), "gradients finis");
        List<String> dead = new ArrayList<>();
        Map<String, Double> byModule = new TreeMap<>();
        for (Param p : m.ps.all()) {
            double s = 0;
            for (double x : p.g) s += Math.abs(x);
            String module = p.name.split("\\.")[0] + (p.name.startsWith("attn") ? "." + p.name.split("\\.")[1] : "");
            byModule.merge(module, s, Double::sum);
            if (s == 0.0 && !p.name.contains(".b")) dead.add(p.name);
        }
        System.out.println("TEST13 somme |gradient| par module : " + byModule);
        for (Map.Entry<String, Double> e : byModule.entrySet()) assertTrue(e.getValue() > 0, "module sans gradient : " + e.getKey());
        assertTrue(dead.isEmpty(), "paramètres sans aucun gradient : " + dead);
    }

    /** TEST 14 — Sauvegarde et restauration du modèle et du graphe : mêmes concepts, mêmes embeddings, mêmes inférences. */
    @Test
    public void test14_serializationRoundTrip() throws Exception {
        RcrnModel m = TestModels.temporal();
        File f = new File("target/rcrn-test-model.json");
        ModelSerializer.save(m, f);
        RcrnModel m2 = ModelSerializer.load(f);
        assertEquals(m.parameterCount(), m2.parameterCount());
        for (int i = 0; i < 20; i++) {
            TemporalScenario s = scenario(1 + i % 5, 50 + i);
            Tape.reset();
            RecursiveReasoner.Result a = new RecursiveReasoner(m).run(s, false);
            Tape.reset();
            RecursiveReasoner.Result b = new RecursiveReasoner(m2).run(s, false);
            assertEquals(a.answer, b.answer);
            assertEquals(a.thoughts.size(), b.thoughts.size());
            for (int k = 0; k < a.thoughts.size(); k++) assertEquals(a.thoughts.get(k), b.thoughts.get(k));
        }
        // graphe d'une inférence : sérialisation JSON complète
        Tape.reset();
        RecursiveReasoner.Result r = new RecursiveReasoner(m).run(scenario(3, 99), false);
        ConceptGraph g2 = ConceptGraph.fromJson(r.graph.toJson());
        assertEquals(r.graph.nodeCount(), g2.nodeCount());
        assertEquals(r.graph.relations().size(), g2.relations().size());
        for (Concept c : r.graph.concepts()) {
            Concept d = g2.get(c.id);
            assertEquals(c.type, d.type);
            assertEquals(c.status, d.status);
            assertArrayEquals(c.embedding.v, d.embedding.v, 0.0);
            assertEquals(c.provenance == null, d.provenance == null);
        }
    }

    /** TEST 15 — Robustesse : cycles, nœuds manquants, dimensions, NaN/Inf, mémoire, explosion combinatoire, arrêt, reproductibilité. */
    @Test
    public void test15_robustness() throws Exception {
        // cycles conceptuels refusés
        ConceptGraph g = new ConceptGraph();
        for (String id : List.of("A", "B", "C")) g.add(new Concept(id, id, ConceptType.PROPOSITION, EpistemicStatus.HYPOTHESIS, Mat.row(0)));
        g.relate("B", "A", fr.rcrn.graph.RelationType.DERIVED_FROM);
        g.relate("C", "B", fr.rcrn.graph.RelationType.DERIVED_FROM);
        assertThrows(IllegalStateException.class, () -> g.relate("A", "C", fr.rcrn.graph.RelationType.DERIVED_FROM));
        // nœuds manquants
        assertThrows(IllegalArgumentException.class, () -> g.relate("A", "Z", fr.rcrn.graph.RelationType.IS_A));
        // dimensions incorrectes
        assertThrows(IllegalArgumentException.class, () -> Ops.matmul(new Mat(2, 3), new Mat(4, 5)));
        // NaN / Inf : un fichier de modèle corrompu est refusé
        File bad = new File("target/rcrn-bad-model.json");
        RcrnModel m = new RcrnModel(new RcrnConfig());
        ModelSerializer.save(m, bad);
        String txt = Files.readString(bad.toPath());
        Files.writeString(bad.toPath(), txt.replaceFirst("\\[", "[1e999,").replace("1e999", "1.7976931348623157E309"));
        assertThrows(Exception.class, () -> ModelSerializer.load(bad));
        // mémoire : le graphe plafonne
        ConceptGraph small = new ConceptGraph(3);
        for (int i = 0; i < 3; i++) small.add(new Concept("N" + i, "n", ConceptType.ENTITY, EpistemicStatus.FACT, Mat.row(0)));
        assertThrows(IllegalStateException.class, () -> small.add(new Concept("N9", "n", ConceptType.ENTITY, EpistemicStatus.FACT, Mat.row(0))));
        // explosion combinatoire / arrêt : le raisonnement est borné par maxSteps, même avec un modèle non entraîné
        RcrnConfig cfg = new RcrnConfig();
        cfg.maxSteps = 3;
        RcrnModel untrained = new RcrnModel(cfg);
        Tape.reset();
        RecursiveReasoner.Result res = new RecursiveReasoner(untrained).run(scenario(6, 7), false);
        assertTrue(res.thoughts.size() <= 3);
        assertTrue(res.graph.nodeCount() <= 3 + 8 + 4, "croissance du graphe bornée : " + res.graph.nodeCount());
        assertFalse(res.graph.hasCycle());
        // reproductibilité : même graine, même entraînement, mêmes résultats
        List<TemporalScenario> data = ExperimentData.make(1, 20, new int[] { 1, 2 }, WorldVocabulary.DOMAIN_TRANSPORT, TemporalScenarioGenerator.PairPolicy.ONLY_SEEN);
        double[] losses = new double[2];
        List<Integer> answers = new ArrayList<>();
        for (int run = 0; run < 2; run++) {
            RcrnConfig c = new RcrnConfig();
            c.seed = 5;
            RcrnModel mm = new RcrnModel(c);
            ModelTrainer.History h = ModelTrainer.train(mm.ps, ModelTrainer.temporalSamples(mm, data), 2, 8, c.lr, c.clipNorm, 5, null, 100, null);
            losses[run] = h.epochLoss.get(1);
            Tape.reset();
            answers.add(new RecursiveReasoner(mm).run(data.get(0), false).answer);
            assertTrue(mm.ps.allFinite());
        }
        assertEquals(losses[0], losses[1], 1e-12, "entraînement reproductible");
        assertEquals(answers.get(0), answers.get(1));
    }
}
