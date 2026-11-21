package fr.rcrn.cogloop.ctrl;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.*;
import java.nio.file.*;
import java.util.*;
import org.junit.jupiter.api.Test;

/** Separation appris/calcule, non-fuite, comportement par defaut, determinisme d'execution, limites de ressources. */
public class CtrlSeparationTest {
    private static final Path SRC = Paths.get("src/main/java/fr/rcrn/cogloop");

    private static String read(String rel) throws Exception { return Files.readString(SRC.resolve(rel)); }

    @Test void lesClassesDInferenceNImportentNiExecuteurNiSolveurNiLegalite() throws Exception {
        for (String f : List.of("ctrl/CtrlNet.java", "ctrl/CtrlAgent.java", "ctrl/StepBuilder.java", "ctrl/Step.java", "ctrl/Arm.java", "ctrl/OpSkill.java",
                "bridge/EventBridge.java", "bridge/EventCodec.java", "bridge/StateReader.java")) {
            String s = read(f).replaceAll("(?s)/\\*.*?\\*/", "").replaceAll("//.*", "");
            for (String forbidden : List.of("ExecState", "ExactSolver", "legalActions", "Needs", "GreedyAgent", "SearchAgent", "Teacher", "Verifier.verify", "startRejection", "solveOnline", "Scenario", "obs.state()", "o.state()"))
                assertFalse(s.contains(forbidden), f + " ne doit pas utiliser " + forbidden);
        }
    }

    @Test void lesPasNePortentNiEtiquetteNiHypotheseALInference() {
        Instance in = CtrlTestSupport.sample(Split.TRAIN, 2, 4, 6, 5).get(0);
        List<Step> seen = new ArrayList<>();
        CtrlAgent ag = new CtrlAgent(new CtrlNet(Arm.FULL, 1, 8, 10, 2, 3), "x").chooser((s, lg) -> { seen.add(s); int b = 0; for (int j = 0; j < lg.length; j++) if (s.valid[j] && lg[j] > lg[b]) b = j; return b; });
        Episode.run(in.scenario, in.id, Blind.wrap(ag), 1, Renderer.Paraphrases.TRAIN, 5);
        assertFalse(seen.isEmpty());
        for (Step s : seen) { assertNull(s.target); assertNull(s.ready); }
    }

    @Test void caracteristiquesDeNoeudsSontLesFaitsBrutsDeLEnonceEtDuFlux() {
        // les colonnes dynamiques sont : termine, void, en cours, restant, but, retard, mode en cours x2 ; puis 13 colonnes statiques de l'enonce.
        // Aucune colonne ne depend des PREREQUIS : deux taches de meme specification mais de prerequis differents ont des vecteurs identiques.
        Statement st = CtrlBridgeFixtures.tiny(30, List.of("c"));
        StepBuilder sb = new StepBuilder(st, true);
        Step s = sb.build(new Observation(0, true, List.of(), null, () -> List.of(), null, 0));
        // b (indice 1) et c (indice 2) sont de specifications differentes ; on verifie l'absence de signal « pret » : a (sans prerequis) et d (sans prerequis) ont
        // le MEME drapeau dynamique que b (dont le prerequis n'est pas fait) : tous « ni fait ni en cours »
        for (int i = 0; i < 4; i++) { assertEquals(0, s.nodes[i][0]); assertEquals(0, s.nodes[i][2]); }
        // le masque ne distingue pas les taches pretes des autres : START(b,0) (prerequis manquant) est bien forme, donc autorise
        assertTrue(s.valid[Step.startIndex(st.taskIndex("b"), 0)]);
        assertTrue(s.valid[Step.startIndex(st.taskIndex("b"), 1)]);
        assertFalse(s.valid[Step.startIndex(st.taskIndex("a"), 1)]);   // mode inexistant : mal forme
        assertFalse(s.valid[s.abortIndex(st.taskIndex("a"))]);          // rien en cours
        // drapeau de but seulement pour c
        assertEquals(1, s.nodes[st.taskIndex("c")][4]); assertEquals(0, s.nodes[st.taskIndex("a")][4]);
    }

    @Test void ablationSansButEffaceTousLesSignauxDeBut() {
        Statement st = CtrlBridgeFixtures.tiny(30, List.of("c", "d"));
        Step s = new StepBuilder(st, false).build(new Observation(0, true, List.of(), null, () -> List.of(), null, 0));
        for (int i = 0; i < 4; i++) assertEquals(0, s.nodes[i][4]);
        assertEquals(0, s.global[Step.GLOBAL_F - 1]);
    }

    @Test void memoireDesRejetsMasqueLActionRejeteeJusquAuChangementDEtat() {
        Statement st = CtrlBridgeFixtures.tiny(30, List.of("c"));
        StepBuilder sb = new StepBuilder(st, true);
        sb.build(new Observation(0, true, List.of(), null, () -> List.of(), null, 0));
        Action bad = Action.start("b", 0);
        Step s = sb.build(new Observation(0, false, List.of(Event.rejected(0, "PREREQ_MISSING", bad)), null, () -> List.of(), null, 0));
        assertFalse(s.valid[Step.startIndex(st.taskIndex("b"), 0)]);
        assertTrue(s.valid[Step.startIndex(st.taskIndex("b"), 1)]);
        Step s2 = sb.build(new Observation(1, true, List.of(), null, () -> List.of(), null, 0));   // nouveau tick
        assertTrue(s2.valid[Step.startIndex(st.taskIndex("b"), 0)]);
    }

    @Test void executionLibreDeterministeEtSansExceptionSurReseauNonEntraine() {
        CtrlNet net = new CtrlNet(Arm.FULL, 4, 8, 10, 3, 3);
        for (Instance in : CtrlTestSupport.sample(Split.VALIDATION, 5, 8, 10, 77)) {
            EpisodeResult a = Episode.run(in.scenario, in.id, Blind.wrap(new CtrlAgent(net, "x")), 1, Renderer.Paraphrases.TRAIN, 5);
            EpisodeResult b = Episode.run(in.scenario, in.id, Blind.wrap(new CtrlAgent(net, "x")), 1, Renderer.Paraphrases.TRAIN, 5);
            assertEquals(a.log().size(), b.log().size());
            for (int i = 0; i < a.log().size(); i++) assertEquals(a.log().get(i), b.log().get(i));
            Verifier.Verdict v = Verifier.verify(in.scenario, a.log(), a.success(), a.finishTime(), !a.status().equals("STUCK"));
            assertTrue(v.consistent(), v.discrepancies().toString());   // l'executeur exact reste le verificateur
        }
    }

    @Test void limitesDeLaPileDeContexteEtDeLaMemoireRespectees() {
        CtrlNet net = new CtrlNet(Arm.FULL, 6, 8, 10, 3, 3);
        Instance in = CtrlTestSupport.sample(Split.VALIDATION, 2, 8, 10, 78).get(0);
        CtrlAgent ag = new CtrlAgent(net, "x");
        Episode.run(in.scenario, in.id, Blind.wrap(ag), 1, Renderer.Paraphrases.TRAIN, 5);
        Map<String, Object> d = ag.diagnostics();
        assertTrue(((Integer) d.get("ledgerDepth")) <= net.slots + 1);
        assertTrue(((Integer) d.get("ledgerTransitions")) >= ((Integer) d.get("passes")) - 1);
        assertTrue(ag.builder().bridge().state().checkIntegrity().isEmpty());
    }

    @Test void blindInterditLaLegalite() {
        Observation o = new Observation(0, true, List.of(), null, () -> { throw new IllegalStateException(); }, null, 0);
        assertThrows(IllegalStateException.class, () -> Blind.of(o).legalActions());
        assertNull(Blind.of(o).state());
    }

    @Test void leMaitreSolveurEnLigneProduitDesEtiquettesCoherentesEtReussit() {
        List<Instance> l = CtrlTestSupport.sample(Split.TRAIN, 8, 4, 7, 123);
        int ok = 0, labelled = 0, total = 0;
        for (Instance in : l) {
            List<Step> steps = Collector.expert(in, true, 20_000);
            for (Step s : steps) { total++; if (s.target != null) { labelled++; double sum = 0; for (double x : s.target) sum += x; assertEquals(1.0, sum, 1e-9);
                for (int j = 0; j < s.target.length; j++) if (s.target[j] > 0) assertTrue(s.valid[j]); assertNotNull(s.ready); } }
            assertFalse(steps.isEmpty());
        }
        assertTrue(labelled >= 0.9 * total);
    }
}
