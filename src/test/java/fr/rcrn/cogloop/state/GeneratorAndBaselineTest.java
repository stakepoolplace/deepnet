package fr.rcrn.cogloop.state;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.state.baseline.*;
import fr.rcrn.cogloop.state.experiment.*;
import fr.rcrn.cogloop.state.experiment.EpisodeGenerator.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Générateur (déterminisme, jeux disjoints) et contrôle textuel (comportements de base, sur lignes écrites à la main). */
public class GeneratorAndBaselineTest {
    private final EpisodeGenerator gen = new EpisodeGenerator();

    @Test
    public void generatorIsDeterministic() {
        Config c = new Config(Lexicon.Split.TEST, Surfaces.B, 60);
        Episode a = gen.generate(c, 42), b = gen.generate(c, 42);
        assertEquals(a, b);
        assertNotEquals(a.signature(), gen.generate(c, 43).signature());
    }

    @Test
    public void structureIsIndependentOfSurfacesAndNoise() {
        String s0 = gen.generate(new Config(Lexicon.Split.VAL, Surfaces.A, 0), 7).signature();
        assertEquals(s0, gen.generate(new Config(Lexicon.Split.VAL, Surfaces.B, 150), 7).signature());
        assertEquals(gen.generate(new Config(Lexicon.Split.VAL, Surfaces.A, 0), 7).probes(), gen.generate(new Config(Lexicon.Split.VAL, Surfaces.B, 150), 7).probes());
    }

    @Test
    public void validationAndTestAreDisjointBySignatureAndVocabulary() {
        Set<String> val = new HashSet<>(), test = new HashSet<>();
        for (int i = 0; i < 300; i++) {
            val.add(gen.generate(new Config(Lexicon.Split.VAL, Surfaces.A, 0), StateExperiment.VAL_SEED + i).signature());
            test.add(gen.generate(new Config(Lexicon.Split.TEST, Surfaces.A, 0), StateExperiment.TEST_SEED + i).signature());
        }
        assertEquals(300, val.size());
        assertEquals(300, test.size());
        val.retainAll(test);
        assertTrue(val.isEmpty());
        assertTrue(Collections.disjoint(Lexicon.subjects(Lexicon.Split.VAL), Lexicon.subjects(Lexicon.Split.TEST)));
    }

    @Test
    public void noiseLinesAreCountedAndSurfaceShapesDiffer() {
        Episode e0 = gen.generate(new Config(Lexicon.Split.TEST, Surfaces.A, 0), 5), e1 = gen.generate(new Config(Lexicon.Split.TEST, Surfaces.A, 100), 5);
        assertEquals(e0.events().size() + 100, e1.events().size());
        Episode b = gen.generate(new Config(Lexicon.Split.TEST, Surfaces.B, 0), 5);
        for (EpisodeEvent e : b.events()) if (e instanceof EpisodeEvent.Observe o) assertFalse(o.surface().contains(" indique que ") || o.surface().startsWith("[obs] Relevé"));
    }

    @Test
    public void probesAreInternallyConsistent() {
        Episode e = gen.generate(new Config(Lexicon.Split.VAL, Surfaces.A, 0), 11);
        assertEquals(11, e.probes().facts().size());
        assertEquals(3, e.probes().facts().stream().filter(Episode.FactProbe::conflict).count());
        assertEquals(4, e.probes().hypotheses().stream().filter(Episode.HypProbe::nonFact).count());
        assertTrue(e.probes().expectedConstraints().size() >= 1);
    }

    @Test
    public void extractorKnowsOnlyFormsAAndLexicalIsShapeFree() {
        PatternExtractor pat = new PatternExtractor(PatternExtractor.Mode.PATTERN), lex = new PatternExtractor(PatternExtractor.Mode.LEXICAL);
        String a = "[obs] S3 indique que valve_1 se trouve dans quai.";
        String b = "[obs] valve_1 est installé à quai — S3.";
        assertEquals(1, pat.parse(a).items().size());
        assertEquals(0, pat.parse(b).items().size(), "paraphrase B inconnue du contrôle à motifs");
        assertEquals(1, lex.parse(b).items().size());
        assertEquals("S3", ((PatternExtractor.FactItem) lex.parse(b).items().get(0)).source());
        assertEquals(0, lex.parse("[obs] Il faut désormais controler valve_1.").items().size(), "synonyme d'objectif B inconnu");
        assertEquals(1, pat.parse("[obs] Objectif : inspecter valve_1.").items().size());
        assertTrue(pat.parse("[agent] Je suppose que valve_1 se trouve dans quai.").agent());
    }

    private static EpisodeEvent line(String s) { return new EpisodeEvent.Noise(s); }

    @Test
    public void slidingWindowForgetsAndNaiveVariantPromotesAgentClaims() {
        PatternExtractor pat = new PatternExtractor(PatternExtractor.Mode.PATTERN);
        TextMemory small = new TextMemory("w", 200, true, pat), full = new TextMemory("f", 0, true, pat);
        String fact = "[obs] S1 indique que valve_1 se trouve dans quai.";
        for (TextMemory m : List.of(small, full)) {
            m.feed(line(fact));
            for (int i = 0; i < 10; i++) m.feed(line("[obs] Passage routinier n° " + i + " : rien à signaler sur le circuit c1."));
        }
        assertEquals(MemorySystem.Kind.ABSENT, small.lookup("valve_1", "emplacement").kind());
        assertEquals(MemorySystem.Kind.VALUE, full.lookup("valve_1", "emplacement").kind());
        assertTrue(small.journalChars() <= 200);

        TextMemory naive = new TextMemory("n", 0, false, pat), tagged = new TextMemory("t", 0, true, pat);
        for (TextMemory m : List.of(naive, tagged)) {
            m.feed(line("[agent] Je suppose que valve_2 se trouve dans stock."));
        }
        Proposition hyp = new Proposition("valve_2", "emplacement", "stock");
        assertTrue(naive.isEstablishedFact(hyp), "contrôle naïf : la phrase de l'agent est lue comme un fait");
        assertFalse(tagged.isEstablishedFact(hyp));
    }

    @Test
    public void textGoalStackFollowsEventsInsideWindow() {
        TextMemory m = new TextMemory("t", 0, true, new PatternExtractor(PatternExtractor.Mode.PATTERN));
        m.feed(line("[obs] Objectif : inspecter valve_1."));
        m.feed(line("[obs] Interruption : traiter d'abord reparer valve_2."));
        assertEquals("reparer:valve_2", m.activeGoal());
        m.feed(line("[obs] Retour à la tâche précédente."));
        assertEquals("inspecter:valve_1", m.activeGoal());
        m.feed(line("[obs] Ressource R1 disponible."));
        m.feed(line("[obs] Ressource R2 disponible."));
        m.feed(line("[obs] Ressource R1 retirée."));
        assertEquals(Set.of("ressource:R2"), m.constraints());
    }

    @Test
    public void stateArmReplaysOracleOnNoiseFreeEpisode() {
        // cohérence générateur <-> état (entrée structurée) : vérifie l'oracle, pas une performance comparée
        for (Surfaces s : Surfaces.values()) {
            Episode e = gen.generate(new Config(Lexicon.Split.VAL, s, 30), 3);
            StateMemory m = new StateMemory("STATE", null, null);
            for (EpisodeEvent ev : e.events()) m.feed(ev);
            assertEquals(e.probes().expectedGoal(), m.activeGoal());
            assertEquals(e.probes().expectedConstraints(), m.constraints());
            for (Episode.FactProbe f : e.probes().facts()) {
                MemorySystem.Answer a = m.lookup(f.subject(), f.predicate());
                if (f.conflict()) assertEquals(MemorySystem.Kind.CONFLICT, a.kind());
                else assertEquals(f.expectedObject(), a.value());
            }
            for (Episode.HypProbe h : e.probes().hypotheses()) if (h.nonFact()) assertFalse(m.isEstablishedFact(h.proposition()));
            assertTrue(m.state().checkIntegrity().isEmpty(), m.state().checkIntegrity().toString());
        }
    }
}
