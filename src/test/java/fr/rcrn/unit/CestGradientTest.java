package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Gradients des modules CEST : exactitude par différences finies et couverture (chaque module reçoit un gradient non nul et fini). */
public class CestGradientTest {

    private static CestModel tiny(CestConfig.Variant v, long seed) {
        CestConfig c = new CestConfig();
        c.variant = v;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        return new CestModel(c);
    }

    private static CestSession session(long seed, String family) {
        CestGenerator g = new CestGenerator(seed);
        return switch (family) {
            case "NESTED" -> CestSession.single(g.nested(CestGenerator.Surface.TRAIN));
            case "CONVENTION" -> g.convention(CestGenerator.Surface.TRAIN, false, 1);
            default -> CestSession.single(g.implicitTemp(CestGenerator.Surface.TRAIN, 2, false, false));
        };
    }

    @Test
    public void testFiniteDifferencesMatchForEveryVariant() {
        for (CestConfig.Variant v : CestConfig.Variant.values()) {
            CestModel m = tiny(v, 11);
            CestReasoner rr = new CestReasoner(m);
            CestSession s = session(5, v == CestConfig.Variant.D_EMERGENT_MEMORY ? "CONVENTION" : "NESTED");
            double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
            assertTrue(e < 1e-4, v + " : erreur relative des gradients " + e);
        }
    }

    @Test
    public void testEveryModuleReceivesNonZeroFiniteGradients() {
        for (CestConfig.Variant v : CestConfig.Variant.values()) {
            CestModel m = tiny(v, 13);
            CestReasoner rr = new CestReasoner(m);
            m.ps.zeroGrad();
            for (int i = 0; i < 24; i++) {
                String fam = i % 3 == 0 ? "NESTED" : i % 3 == 1 ? "CONVENTION" : "IMPL";
                CestSession s = session(100 + i, fam);
                Tape.reset();
                Tape.backward(CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)));
            }
            assertTrue(m.ps.allFinite(), v + " : gradients finis");
            Map<String, Double> byModule = new TreeMap<>();
            for (Param p : m.ps.all()) {
                double sum = 0;
                for (double x : p.g) sum += Math.abs(x);
                String module = p.name.split("\\.")[0];
                byModule.merge(module, sum, Double::sum);
            }
            System.out.println("CESTGRAD " + v + " somme |gradient| par module : " + byModule);
            List<String> expected = new ArrayList<>(List.of("enc", "comp", "reify", "skill", "skillnet", "opsel", "pool", "ptrA", "ptrB", "summary", "ctx"));
            // B : le routeur produit le contexte à partir des catégories fixes ; la projection racine (domaine+objectif) n'est pas utilisée -> inerte
            if (v == CestConfig.Variant.B_PREDEFINED_ROUTER) { expected.add("router"); assertEquals(0.0, byModule.getOrDefault("root", 0.0), 1e-12, "B : root.proj inerte"); }
            else expected.add("root");
            // A et B ne combinent qu'UN contexte : un softmax sur un seul élément vaut 1, le modulateur est donc inerte par construction
            // (aucun gradient attendu) ; il ne sert que lorsque PLUSIEURS contextes sont actifs (C, D).
            if (v == CestConfig.Variant.C_EMERGENT || v == CestConfig.Variant.D_EMERGENT_MEMORY) { expected.add("emerge"); expected.add("modulator"); }
            else assertEquals(0.0, byModule.getOrDefault("modulator", 0.0), 1e-12, v + " : modulateur inerte avec un seul contexte");
            if (v == CestConfig.Variant.D_EMERGENT_MEMORY) expected.add("memread");
            for (String mod : expected) assertTrue(byModule.getOrDefault(mod, 0.0) > 0, v + " : module sans gradient : " + mod);
        }
    }

    @Test
    public void testMemoryPathCarriesGradientFromLaterEpisodeToEarlierContext() {
        // le gradient de la perte du 2e épisode (qui lit la mémoire) atteint le réseau d'émergence ayant construit le contexte du 1er
        CestModel m = tiny(CestConfig.Variant.D_EMERGENT_MEMORY, 17);
        CestReasoner rr = new CestReasoner(m);
        CestSession s = session(7, "CONVENTION");
        Tape.reset();
        m.ps.zeroGrad();
        List<CestReasoner.Episode> eps = rr.runSession(s, CestReasoner.Mode.TRAIN, true, false);
        assertTrue(eps.get(1).retrievedMemory, "le 2e épisode lit la mémoire");
        Tape.backward(eps.get(1).loss);              // uniquement la perte du 2e épisode
        double emerge = 0, memread = 0;
        for (Param p : m.ps.all()) {
            double sum = 0;
            for (double x : p.g) sum += Math.abs(x);
            if (p.name.startsWith("emerge")) emerge += sum;
            if (p.name.startsWith("memread")) memread += sum;
        }
        assertTrue(memread > 0, "lecture de mémoire entraînée");
        assertTrue(emerge > 0, "le réseau d'émergence reçoit du gradient depuis l'épisode suivant (via la mémoire)");
    }

    @Test
    public void testFactoredInterfaceGradientsExactAndGateReceivesGradient() {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 21; c.factored = true;
        CestModel m = new CestModel(c);
        // la porte est initialisée à 0 : on l'ouvre un peu pour que le canal « concept » compte dans la vérification
        for (int i = 0; i < m.gate.v.length; i++) m.gate.v[i] = 0.1 * (i % 3 - 1);
        CestReasoner rr = new CestReasoner(m);
        CestSession s = session(9, "NESTED");
        double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
        assertTrue(e < 1e-4, "erreur relative des gradients (FI) " + e);
        m.ps.zeroGrad();
        Tape.reset();
        Tape.backward(CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)));
        double g = 0, rel = 0;
        for (double x : m.gate.g) g += Math.abs(x);
        for (Param p : m.ps.all()) if (p.name.startsWith("fi.rel")) for (double x : p.g) rel += Math.abs(x);
        assertTrue(g > 0 && rel > 0, "la porte et le descripteur relationnel reçoivent du gradient");
    }

    private static CestModel zoomModel(boolean emergence, boolean memory, long seed) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        c.zoom = true; c.zoomEmergence = emergence; c.zoomMemory = memory;
        return new CestModel(c);
    }

    @Test
    public void testZoomVariantsHaveExactGradientsAndEveryFocusModuleLearns() {
        for (boolean z2 : new boolean[] { false, true }) {
            CestModel m = zoomModel(z2, z2, 31);
            CestReasoner rr = new CestReasoner(m);
            CestSession s = session(11, z2 ? "CONVENTION" : "NESTED");
            double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
            assertTrue(e < 1e-4, (z2 ? "Z2" : "Z0") + " : erreur relative des gradients " + e);
            m.ps.zeroGrad();
            for (int i = 0; i < 12; i++) {
                Tape.reset();
                Tape.backward(CestReasoner.sessionLoss(rr.runSession(session(200 + i, z2 ? "CONVENTION" : (i % 2 == 0 ? "NESTED" : "IMPL")), CestReasoner.Mode.TRAIN, true, false)));
            }
            Map<String, Double> by = new TreeMap<>();
            for (Param p : m.ps.all()) { double sum = 0; for (double x : p.g) sum += Math.abs(x); by.merge(p.name.split("\\.")[0] + (p.name.startsWith("focus") ? "." + p.name.split("\\.")[1] : ""), sum, Double::sum); }
            System.out.println("ZOOMGRAD " + (z2 ? "Z2 " : "Z0 ") + by);
            for (String mod : List.of("focus.abs", "focus.nodes", "focus.purposes", "focus.zoom", "focus.key", "focus.op", "focus.ctx", "ptrA", "ptrB", "opsel", "skillnet"))
                assertTrue(by.getOrDefault(mod, 0.0) > 0, (z2 ? "Z2" : "Z0") + " : module sans gradient : " + mod);
            assertTrue(m.ps.allFinite());
        }
    }

    @Test
    public void testRecursiveResultInheritsRoleAndGradientsStayExact() {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 51;
        c.zoom = true; c.recursive = true;
        CestModel m = new CestModel(c);
        CestGenerator g = new CestGenerator(77);
        CestScenario sc = g.implicitTemp(CestGenerator.Surface.TRAIN, 2, false, true);
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(m).run(sc, null, CestReasoner.Mode.TF, false);
        assertEquals(2, ep.resultIds.size());
        String r1 = ep.resultIds.get(0);
        assertTrue(ep.graph.hasRelation("G", r1, fr.rcrn.graph.RelationType.ABOUT), "le résultat reprend le focus de l'objectif");
        boolean successorRewired = false;
        for (fr.rcrn.graph.ConceptRelation rel : ep.graph.relations()) if (rel.type() == fr.rcrn.graph.RelationType.AFTER && rel.target().equals(r1)) successorRewired = true;
        assertTrue(successorRewired, "le modificateur suivant suit désormais le résultat (étape auto-similaire)");
        CestSession s = CestSession.single(sc);
        CestReasoner rr = new CestReasoner(m);
        double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
        assertTrue(e < 1e-4, "gradients (récursif) : " + e);
    }

    @Test
    public void testUnfamiliarTokensAreTrackedAndAnonymisedAtInference() throws Exception {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 52;
        c.zoom = true; c.unfamiliarAnon = true;
        CestModel m = new CestModel(c);
        CestGenerator g = new CestGenerator(78);
        CestScenario phys = g.implicitPhys(CestGenerator.Surface.TRAIN);
        Tape.reset();
        new CestReasoner(m).run(phys, null, CestReasoner.Mode.TRAIN, false);
        assertTrue(m.reasoningTokens.contains(phys.facts.get(0).predicate), "les jetons du raisonnement sont mémorisés");
        assertFalse(m.reasoningTokens.contains("GOAL_ARRIVAL_TIME"), "un jeton jamais vu en raisonnement n'est pas familier");
        java.io.File f = new java.io.File("target/unfamiliar_roundtrip.json");
        CestModelSerializer.save(m, f);
        assertEquals(m.reasoningTokens, CestModelSerializer.load(f).reasoningTokens);
        // au test, un épisode temporel (jetons non familiers) est traité différemment avec et sans anonymisation
        CestScenario tmp = g.implicitTemp(CestGenerator.Surface.TRAIN, 1, false, true);
        Tape.reset();
        CestReasoner.Episode a = new CestReasoner(m).run(tmp, null, CestReasoner.Mode.TF, false);
        c.unfamiliarAnon = false;
        Tape.reset();
        CestReasoner.Episode b = new CestReasoner(m).run(tmp, null, CestReasoner.Mode.TF, false);
        assertNotEquals(a.pointerAWeights.get(0)[0], b.pointerAWeights.get(0)[0], 0.0, "l'anonymisation des jetons non familiers modifie bien la lecture");
    }

    @Test
    public void testActiveSetRewritingHidesConsumedNodesAndKeepsProvenance() {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 61;
        c.zoom = true; c.recursive = true; c.activeSet = true;
        CestModel m = new CestModel(c);
        CestScenario sc = new CestGenerator(79).implicitTemp(CestGenerator.Surface.TRAIN, 2, false, true);
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(m).run(sc, null, CestReasoner.Mode.TF, false);
        assertEquals(2, ep.resultIds.size());
        assertTrue(ep.pointerNodes.get(0).contains("F0"), "au pas 1 tous les faits sont actifs");
        String base = "F" + sc.gold.get(0).a, mod = "F" + sc.gold.get(0).b;
        assertFalse(ep.pointerNodes.get(1).contains(base) || ep.pointerNodes.get(1).contains(mod), "au pas 2, les nœuds consommés ont quitté l'ensemble actif");
        assertTrue(ep.pointerNodes.get(1).contains(ep.resultIds.get(0)), "le résultat est actif");
        assertTrue(ep.graph.contains(base) && ep.graph.contains(mod) && ep.graph.hasRelation(ep.resultIds.get(0), base, fr.rcrn.graph.RelationType.DERIVED_FROM), "la provenance est conservée dans le graphe");
        CestSession s = CestSession.single(sc);
        CestReasoner rr = new CestReasoner(m);
        double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 6, 3);
        assertTrue(e < 1e-4, "gradients (ensemble actif) : " + e);
    }

    @Test
    public void testResultNodesReceiveZoomVectorsAndInheritTokens() {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = 71;
        c.zoom = true; c.recursive = true; c.activeSet = true;
        CestModel m = new CestModel(c);
        CestScenario sc = new CestGenerator(80).implicitTemp(CestGenerator.Surface.TRAIN, 2, false, true);
        Tape.reset();
        CestReasoner.Episode ep = new CestReasoner(m).run(sc, null, CestReasoner.Mode.TF, false);
        String r1 = ep.resultIds.get(0);
        // régression : les résultats (identifiants « C… ») doivent apparaître dans le graphe de focalisation avec des liens vers des jetons
        fr.rcrn.neural.ZoomBinding zb = new fr.rcrn.neural.ZoomBinding(m, fr.rcrn.world.cest.CestOntology.standard(), 1);
        zb.beginEpisode(false);
        java.util.List<fr.rcrn.concept.Concept> order = new java.util.ArrayList<>();
        for (fr.rcrn.concept.Concept x : ep.graph.concepts()) if (!x.id.startsWith("F") || x.id.equals("F" + sc.gold.get(1).b)) order.add(x);
        Tape.reset();
        fr.rcrn.neural.ZoomBinding.Cycle cy = zb.build(sc, ep.graph, order, null);
        assertNotNull(cy.keyVec(r1), "le résultat a un vecteur de clé issu du zoom");
        assertNotNull(cy.opVec(r1), "le résultat a un vecteur d'opération issu du zoom");
        int resultTokenEdges = 0;
        for (fr.rcrn.focus.FocusGraph.Edge e : cy.fg.edges()) if (cy.fg.label(e.src()).equals(r1) && e.type() >= CestModel.R_SLOT_SUBJ && e.type() <= CestModel.R_SLOT_UNIT) resultTokenEdges++;
        assertEquals(3, resultTokenEdges, "en réécriture complète, le résultat hérite des 3 jetons (sujet, prédicat, unité) de l'accumulateur");
    }
}
