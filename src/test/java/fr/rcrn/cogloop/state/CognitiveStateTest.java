package fr.rcrn.cogloop.state;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.concept.Concept;
import fr.rcrn.concept.EpistemicStatus;
import fr.rcrn.graph.RelationType;
import fr.rcrn.neural.ad.Mat;
import fr.rcrn.neural.ad.Param;

import java.util.*;

import org.junit.jupiter.api.Test;

/**
 * Invariants de l'état cognitif (MVP 1). Aucun module appris dans ce paquet : il n'y a donc pas de test de gradient ;
 * on vérifie en revanche que les opérations d'état ne modifient aucun poids de la couche vectorielle.
 */
public class CognitiveStateTest {
    private static final Set<String> FUNC = Set.of("emplacement", "etat");
    private static Proposition p(String s, String pr, String o) { return new Proposition(s, pr, o); }
    private static CognitiveState st() { return new CognitiveState(FUNC); }

    @Test
    public void observationCreatesFactWithProvenance() {
        CognitiveState s = st();
        CognitiveState.ObserveResult r = s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", "texte"));
        assertTrue(r.created());
        Concept c = s.graph().get(r.conceptId());
        assertEquals(EpistemicStatus.FACT, c.status);
        assertEquals(List.of("src:S1"), c.provenance.sources());
        assertTrue(s.graph().hasRelation(c.id, "src:S1", RelationType.DERIVED_FROM));
        for (String comp : c.components) assertTrue(s.graph().hasRelation(c.id, comp, RelationType.DERIVED_FROM));
        CognitiveState.Lookup l = s.lookup("v1", "emplacement");
        assertEquals(CognitiveState.LookupKind.VALUE, l.kind());
        assertEquals(List.of("S1"), l.candidates().get(0).sources());
        assertTrue(s.checkIntegrity().isEmpty(), s.checkIntegrity().toString());
    }

    @Test
    public void corroborationAddsSourceWithoutDuplicatingFact() {
        CognitiveState s = st();
        s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", null));
        CognitiveState.ObserveResult r = s.observe(new Observation(p("v1", "emplacement", "nord"), "S2", null));
        assertFalse(r.created());
        assertEquals(1, s.facts().size());
        assertEquals(List.of("S1", "S2"), s.lookup("v1", "emplacement").candidates().get(0).sources());
        assertTrue(s.contradictions().isEmpty());
        assertTrue(s.checkIntegrity().isEmpty());
    }

    @Test
    public void contradictionIsDetectedAndResolvedWithCascade() {
        CognitiveState s = st();
        s.observe(new Observation(p("v1", "etat", "actif"), "S1", null));
        CognitiveState.ObserveResult r = s.observe(new Observation(p("v1", "etat", "arrete"), "S2", null));
        assertEquals(1, r.newContradictions().size());
        assertEquals(CognitiveState.LookupKind.CONFLICT, s.lookup("v1", "etat").kind());
        assertEquals(1, s.contradictions().size());
        String keep = s.lookup("v1", "etat").candidates().get(0).conceptId();
        String drop = s.lookup("v1", "etat").candidates().get(1).conceptId();
        Thought res = s.recordResult("calcul", "x", List.of(drop));
        assertEquals(EpistemicStatus.HYPOTHESIS, s.graph().get(res.conceptId()).status);
        List<String> inv = s.resolve(keep);
        assertTrue(inv.contains(drop));
        assertTrue(inv.contains(res.conceptId()), "le résultat dérivé du fait invalidé doit l'être aussi");
        assertEquals(CognitiveState.LookupKind.VALUE, s.lookup("v1", "etat").kind());
        assertTrue(s.contradictions().isEmpty());
        assertTrue(s.checkIntegrity().isEmpty(), s.checkIntegrity().toString());
    }

    @Test
    public void nonFunctionalPredicateIsNotAContradiction() {
        CognitiveState s = st();
        s.observe(new Observation(p("v1", "couleur", "rouge"), "S1", null));
        s.observe(new Observation(p("v1", "couleur", "bleu"), "S2", null));
        assertEquals(CognitiveState.LookupKind.VALUE, s.lookup("v1", "couleur").kind());
        assertTrue(s.contradictions().isEmpty());
    }

    @Test
    public void verbalizationNeverBecomesFact() {
        CognitiveState s = st();
        s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", null));
        int facts = s.facts().size();
        Utterance u = new Utterance("phrase", List.of(p("v1", "emplacement", "nord"), p("v1", "emplacement", "sud"), p("v2", "etat", "actif")));
        List<Thought> ts = s.ingestVerbalization(u, "u1", 0.5);
        assertEquals(3, ts.size());
        assertEquals(facts, s.facts().size(), "aucune affirmation verbalisée ne doit créer de fait");
        assertEquals(1, s.factCount());
        for (HypothesisItem h : s.hypotheses()) assertEquals(List.of("verb:u1"), h.sources());
        assertFalse(s.isEstablishedFact(p("v1", "emplacement", "sud")));
        assertFalse(s.isEstablishedFact(p("v2", "etat", "actif")));
        assertEquals(SourceKind.VERBALIZATION, s.sourceKind("verb:u1"));
        assertTrue(s.checkIntegrity().isEmpty());
    }

    @Test
    public void observeApiRefusedForVerbalizationAndProposeRefusedForObservation() {
        CognitiveState s = st();
        assertThrows(IllegalArgumentException.class, () -> s.propose(p("a", "etat", "x"), new SourceRef("S1", SourceKind.OBSERVATION), 0.5));
        s.propose(p("a", "etat", "x"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        assertThrows(IllegalArgumentException.class, () -> s.observe(new Observation(p("a", "etat", "x"), "verb:1", null)),
                "un identifiant déclaré comme verbalisation ne peut pas servir de source d'observation");
    }

    @Test
    public void verificationOutcomes() {
        CognitiveState s = st();
        s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", null));
        FactVerifier fv = new FactVerifier();
        Thought ok = s.propose(p("v1", "emplacement", "nord"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        Thought bad = s.propose(p("v1", "emplacement", "sud"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        Thought unk = s.propose(p("v9", "etat", "actif"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        assertEquals(VerificationState.VERIFIED, s.verify(ok.id(), fv).state());
        assertEquals(VerificationState.REFUTED, s.verify(bad.id(), fv).state());
        assertEquals(VerificationState.UNVERIFIABLE, s.verify(unk.id(), fv).state());
        Concept hOk = s.graph().get(ok.conceptId()), hBad = s.graph().get(bad.conceptId()), hUnk = s.graph().get(unk.conceptId());
        assertEquals(EpistemicStatus.HYPOTHESIS, hOk.status, "une hypothèse confirmée n'est pas promue : le fait existait déjà");
        assertTrue(s.graph().hasRelation(hOk.id, s.lookup("v1", "emplacement").candidates().get(0).conceptId(), RelationType.CONFIRMS));
        assertEquals(EpistemicStatus.INVALIDATED, hBad.status);
        assertTrue(s.graph().hasRelation(hBad.id, s.lookup("v1", "emplacement").candidates().get(0).conceptId(), RelationType.REFUTES));
        assertEquals(EpistemicStatus.HYPOTHESIS, hUnk.status);
        assertEquals(1, s.facts().size());
        assertTrue(s.checkIntegrity().isEmpty());
        assertEquals(VerificationState.REFUTED, s.thoughts().stream().filter(t -> t.id().equals(bad.id())).findFirst().get().verification());
    }

    @Test
    public void verifyPendingTouchesOnlyUnverifiedHypotheses() {
        CognitiveState s = st();
        s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", null));
        s.ingestVerbalization(new Utterance("x", List.of(p("v1", "emplacement", "nord"), p("v3", "etat", "actif"))), "u", 0.5);
        assertEquals(2, s.verifyPending(new FactVerifier()).size());
        assertEquals(0, s.verifyPending(new FactVerifier()).size());
    }

    @Test
    public void goalStackSemantics() {
        CognitiveState s = st();
        GoalSpec a = GoalSpec.of("inspecter", "v1"), b = GoalSpec.of("reparer", "v2"), c = GoalSpec.of("calibrer", "v3");
        assertNull(s.activeGoal());
        s.setGoal(a);
        s.interrupt(b);
        assertEquals(b, s.activeGoal());
        assertEquals(List.of(a, b), s.goalStack());
        assertTrue(s.resume());
        assertEquals(a, s.activeGoal(), "après l'interruption le but initial est restauré");
        assertFalse(s.resume(), "rien à reprendre");
        s.setGoal(c);
        assertEquals(List.of(c), s.goalStack());
        assertEquals(EpistemicStatus.GOAL, s.graph().concepts().stream().filter(x -> x.name.equals("calibrer v3")).findFirst().get().status);
        assertTrue(s.checkIntegrity().isEmpty(), s.checkIntegrity().toString());
    }

    @Test
    public void constraintsAddRemove() {
        CognitiveState s = st();
        s.addConstraint(new ConstraintSpec("ressource", "R1"));
        s.addConstraint(new ConstraintSpec("ressource", "R2"));
        s.addConstraint(new ConstraintSpec("ressource", "R2"));
        assertEquals(new TreeSet<>(List.of("ressource:R1", "ressource:R2")), s.constraints());
        assertTrue(s.removeConstraint(new ConstraintSpec("ressource", "R1")));
        assertFalse(s.removeConstraint(new ConstraintSpec("ressource", "R1")));
        assertEquals(new TreeSet<>(List.of("ressource:R2")), s.constraints());
        s.addConstraint(new ConstraintSpec("ressource", "R1"));
        assertEquals(2, s.constraints().size());
        assertTrue(s.checkIntegrity().isEmpty());
    }

    @Test
    public void resultsMustDeriveFromActiveFacts() {
        CognitiveState s = st();
        String f = s.observe(new Observation(p("v1", "etat", "actif"), "S1", null)).conceptId();
        s.propose(p("v1", "etat", "x"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        String hyp = s.hypotheses().get(0).conceptId();
        assertThrows(IllegalArgumentException.class, () -> s.recordResult("r", "1", List.of(hyp)), "un résultat ne dérive pas d'une hypothèse");
        assertThrows(IllegalArgumentException.class, () -> s.recordResult("r", "1", List.of()));
        Thought t = s.recordResult("r", "1", List.of(f));
        assertEquals(ThoughtKind.RESULT, t.kind());
        assertNotEquals(EpistemicStatus.FACT, s.graph().get(t.conceptId()).status);
        assertTrue(s.graph().hasRelation(t.conceptId(), f, RelationType.DERIVED_FROM));
        assertTrue(s.checkIntegrity().isEmpty(), s.checkIntegrity().toString());
    }

    @Test
    public void resourceLimitsAreEnforced() {
        CognitiveState s = new CognitiveState(FUNC, new CognitiveState.Limits(1000, 3, 2, 1000), null);
        for (int i = 0; i < 3; i++) s.observe(new Observation(p("v" + i, "etat", "actif"), "S1", null));
        assertThrows(IllegalStateException.class, () -> s.observe(new Observation(p("v9", "etat", "actif"), "S1", null)));
        s.propose(p("h1", "etat", "x"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        s.propose(p("h2", "etat", "x"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        assertThrows(IllegalStateException.class, () -> s.propose(p("h3", "etat", "x"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5));
        CognitiveState tiny = new CognitiveState(FUNC, new CognitiveState.Limits(4, 100, 100, 100), null);
        assertThrows(IllegalStateException.class, () -> tiny.observe(new Observation(p("a", "etat", "actif"), "S1", null)));
    }

    @Test
    public void integrityCheckDetectsTampering() {
        CognitiveState s = st();
        s.propose(p("v1", "etat", "x"), new SourceRef("verb:1", SourceKind.VERBALIZATION), 0.5);
        assertTrue(s.checkIntegrity().isEmpty());
        s.graph().get(s.hypotheses().get(0).conceptId()).status = EpistemicStatus.FACT;   // promotion illégale simulée
        assertFalse(s.checkIntegrity().isEmpty(), "une hypothèse verbalisée promue en FACT doit être détectée");
    }

    private static CognitiveState scripted() {
        CognitiveState s = new CognitiveState(FUNC);
        s.addConstraint(new ConstraintSpec("ressource", "R1"));
        s.setGoal(GoalSpec.of("inspecter", "v1"));
        s.observe(new Observation(p("v1", "etat", "actif"), "S1", "t"));
        s.observe(new Observation(p("v1", "etat", "arrete"), "S2", "t"));
        s.ingestVerbalization(new Utterance("u", List.of(p("v2", "etat", "actif"))), "u1", 0.5);
        s.verifyPending(new FactVerifier());
        s.interrupt(GoalSpec.of("reparer", "v2"));
        s.resume();
        return s;
    }

    @Test
    public void deterministicDigest() {
        assertEquals(scripted().digest(), scripted().digest());
        CognitiveState other = scripted();
        other.addConstraint(new ConstraintSpec("ressource", "R2"));
        assertNotEquals(scripted().digest(), other.digest());
    }

    @Test
    public void vectorLayerAttachesVectorsWithoutChangingWeights() {
        VectorLayer vl = new VectorLayer(8, 16, List.of("v1", "etat", "actif", "arrete"), 3L);
        double before = 0;
        for (Param pm : vl.params.all()) for (double x : pm.v) before += x;
        CognitiveState s = new CognitiveState(FUNC, CognitiveState.Limits.defaults(), vl);
        String id = s.observe(new Observation(p("v1", "etat", "actif"), "S1", null)).conceptId();
        s.observe(new Observation(p("inconnu", "etat", "actif"), "S1", null));
        Mat v = s.vectorOf(id);
        assertNotNull(v);
        assertEquals(8, v.c);
        for (double x : v.v) assertTrue(Double.isFinite(x));
        assertNull(s.vectorOf(s.lookup("inconnu", "etat").candidates().get(0).conceptId()), "hors lexique : pas de vecteur inventé");
        assertNotNull(s.graph().get("v1").embedding);
        double after = 0;
        for (Param pm : vl.params.all()) for (double x : pm.v) after += x;
        assertEquals(before, after, 0.0, "l'état ne modifie aucun poids");
        VectorLayer vl2 = new VectorLayer(8, 16, List.of("v1", "etat", "actif", "arrete"), 3L);
        assertArrayEquals(v.v, vl2.proposition(p("v1", "etat", "actif")).v, 0.0, "mêmes graines, mêmes vecteurs");
        assertTrue(Math.abs(VectorLayer.cosine(v, v) - 1) < 1e-9);
    }

    @Test
    public void templateVerbalizerUsesSelectionOnlyAndRoundTripIsSafe() {
        CognitiveState s = new CognitiveState(FUNC);
        s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", "TEXTE_BRUT_SECRET"));
        s.observe(new Observation(p("v2", "etat", "actif"), "S1", "x"));
        s.observe(new Observation(p("v2", "etat", "arrete"), "S2", "x"));
        s.setGoal(GoalSpec.of("inspecter", "v1"));
        StateSelection sel = s.select(Selectors.goalRelevant(10, 2));
        assertEquals("v1", sel.facts().get(0).proposition().subject(), "les faits de la cible de l'objectif passent d'abord");
        Utterance u = new TemplateVerbalizer(Map.of("emplacement", "se trouve dans")).verbalize(sel);
        assertFalse(u.text().contains("TEXTE_BRUT_SECRET"));
        assertTrue(u.text().contains("v1 se trouve dans nord"));
        assertTrue(u.text().contains("Contesté"));
        assertEquals(List.of(p("v1", "emplacement", "nord")), u.claims(), "les faits contestés ne sont pas affirmés");
        int facts = s.facts().size();
        List<Thought> ts = s.ingestVerbalization(u, "rt", 0.5);
        s.verifyPending(new FactVerifier());
        assertEquals(facts, s.facts().size());
        assertEquals(VerificationState.VERIFIED, s.thoughts().stream().filter(t -> t.id().equals(ts.get(0).id())).findFirst().get().verification());
        assertEquals(u.text(), new TemplateVerbalizer(Map.of("emplacement", "se trouve dans")).verbalize(sel).text(), "déterminisme");
    }

    @Test
    public void llmVerbalizerDryRunNoNetworkAndHallucinationStaysHypothesis() {
        CognitiveState s = new CognitiveState(FUNC);
        s.observe(new Observation(p("v1", "emplacement", "nord"), "S1", "TEXTE_BRUT_SECRET"));
        s.setGoal(GoalSpec.of("inspecter", "v1"));
        DryRunLlmClient client = new DryRunLlmClient(true);
        LlmVerbalizer lv = new LlmVerbalizer(client);
        Utterance u = lv.verbalize(s.select(Selectors.goalRelevant(10, 2)));
        assertEquals(1, client.calls);
        assertFalse(lv.lastPrompt.contains("TEXTE_BRUT_SECRET"), "le prompt est construit depuis la sélection, jamais depuis l'historique");
        assertEquals(2, u.claims().size());
        s.ingestVerbalization(u, "llm1", 0.5);
        s.verifyPending(new FactVerifier());
        assertEquals(1, s.facts().size());
        int refuted = 0;
        for (HypothesisItem h : s.hypotheses()) if (h.verification() == VerificationState.REFUTED) refuted++;
        assertEquals(1, refuted, "l'affirmation inventée est réfutée par le fait observé");
        assertTrue(s.checkIntegrity().isEmpty());
        assertEquals(lv.verbalize(s.select(Selectors.goalRelevant(10, 2))).claims().size() > 0, true);
    }
}
