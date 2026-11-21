package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.agent.*;
import fr.rcrn.cogloop.env.llm.*;
import java.util.*;
import org.junit.jupiter.api.Test;

public class RenderingAndMemoryTest {
    private static List<Event> allEvents() {
        return List.of(Event.resourceDown(3, "presse", 1, 4), Event.resourceUp(7, "presse", 2), Event.taskCancelled(2, "bako"), Event.taskDelayed(5, "kodu", 3),
            Event.goalChange(4, List.of("a1", "a2"), List.of("b1"), 30), Event.goalChange(4, List.of(), List.of("b1"), -1), Event.taskStarted(1, "bako", 1),
            Event.taskCompleted(9, "bako"), Event.taskAborted(6, "bako", "CANCELLED"), Event.rejected(2, "CAPACITY", Action.start("bako", 1)), Event.rejected(2, "OVERCOMMITTED", Action.WAIT));
    }
    @Test void structureParsableExactement() {
        for (Event e : allEvents()) assertEquals(e, Renderer.parseStructured(Renderer.structured(e)));
    }
    @Test void chaqueParaphraseContientTousLesChamps() {
        for (Event e : allEvents()) for (int v = 0; v < 5; v++) {
            String s = Renderer.text(e, v);
            assertFalse(s.contains("{"), s);
            for (Map.Entry<String, String> f : Renderer.fields(e).entrySet()) assertTrue(s.contains(f.getValue()), "champ " + f.getKey() + "=" + f.getValue() + " absent de : " + s);
        }
    }
    @Test void extractionParMotifsSurParaphrasesEntrainementSeulement() {
        for (Event e : allEvents()) {
            for (int v : Renderer.Paraphrases.TRAIN.variants) assertEquals(e, TextMemory.parse(Renderer.text(e, v)), Renderer.text(e, v));
            for (int v : Renderer.Paraphrases.HELDOUT.variants) assertNull(TextMemory.parse(Renderer.text(e, v)), "paraphrase inedite non reconnue : " + Renderer.text(e, v));
        }
    }
    @Test void suiviDEtatParLeFluxEgalLEtatDeLExecuteur() {
        for (Instance in : EnvTestSupport.sample(Split.VALIDATION, 10, 8, 10, 4242)) {
            for (Agent base : List.of(new GreedyAgent(), new RandomValidAgent(), new SearchAgent(200))) {
                StateTracker tr = new StateTracker(in.statement());
                TextMemory tm = new TextMemory(in.statement());
                int[] checks = {0};
                Episode.run(in.scenario, in.id, new Agent() {
                    public String name() { return "spy"; }
                    public void begin(Statement s, long seed) { base.begin(s, seed); }
                    public Action act(Observation o) {
                        tr.observe(o.time, o.events);
                        assertEquals(o.state(), tr.view(), "suivi par evenements structures");
                        tm.append(o.time, o.textLines());                       // paraphrases TRAIN
                        assertEquals(o.state(), tm.view(), "memoire textuelle (motifs)");
                        checks[0]++;
                        return base.act(o);
                    } }, 1, Renderer.Paraphrases.TRAIN, 9);
                assertTrue(checks[0] > 5);
                assertEquals(0, tm.unparsedLines());
            }
        }
    }
    @Test void paraphrasesInediteDegradentLaMemoireTextuelle() {
        Instance in = EnvTestSupport.sample(Split.VALIDATION, 1, 9, 10, 4243).get(0);
        TextMemory tm = new TextMemory(in.statement());
        Episode.run(in.scenario, in.id, new Agent() {
            final GreedyAgent g = new GreedyAgent();
            public String name() { return "spy"; }
            public void begin(Statement s, long seed) { g.begin(s, seed); }
            public Action act(Observation o) { tm.append(o.time, o.textLines()); return g.act(o); } }, 1, Renderer.Paraphrases.HELDOUT, 9);
        assertTrue(tm.unparsedLines() > 0 && tm.parsedLines() == 0);
    }
    @Test void fromViewReproduitLEtat() {
        Instance in = EnvTestSupport.sample(Split.VALIDATION, 1, 9, 10, 4244).get(0);
        ExecState s = ExecState.initial(in.scenario); s.beginTick();
        GreedyAgent g = new GreedyAgent(); g.begin(in.statement(), 1);
        for (int i = 0; i < 25 && s.outcome() == ExecState.Outcome.ONGOING; i++) {
            Action a = GreedyAgent.decide(in.statement(), s.view());
            s.apply(a);
            ExecState c = ExecState.fromView(in.statement(), s.view());
            assertEquals(s.view(), c.view());
        }
    }
}
