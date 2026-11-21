package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import java.util.*;
import org.junit.jupiter.api.Test;

/** Regles de l'executeur exact verifiees sur un scenario minimal ecrit a la main (valeurs attendues calculees a la main). */
public class ExecutorRulesTest {
    private ExecState start(Scenario sc) { ExecState s = ExecState.initial(sc); s.beginTick(); return s; }

    @Test void prerequisitCapaciteStock() {
        ExecState s = start(new Scenario(EnvTestSupport.tiny(20, List.of("c")), List.of()));
        assertEquals("PREREQ_MISSING", s.apply(Action.start("b", 0)).reason());
        assertTrue(s.apply(Action.start("a", 0)).valid());          // consomme le stock s
        assertEquals("CAPACITY", s.apply(Action.start("d", 0)).reason()); // r (cap 1) occupee
        assertEquals("ALREADY_RUNNING", s.apply(Action.start("a", 0)).reason());
        assertEquals("BAD_MODE", s.apply(Action.start("d", 5)).reason());
        s.waitTick(); assertEquals(1, s.t);
        s.waitTick(); assertEquals(2, s.t);                         // a termine au tick 2 (duree 2)
        assertTrue(s.isDone(s.st.taskIndex("a")));
        assertTrue(s.apply(Action.start("b", 0)).valid());
        s.waitTick(); assertTrue(s.isDone(s.st.taskIndex("b")));
        assertTrue(s.apply(Action.start("c", 0)).valid());
        s.waitTick();
        assertEquals(ExecState.Outcome.SUCCESS, s.outcome());
        assertEquals(4, s.finishTime());
    }
    @Test void stockInsuffisant() {
        List<TaskSpec> t = new ArrayList<>(EnvTestSupport.tiny(20, List.of("c")).tasks());
        t.add(new TaskSpec("e", List.of(), List.of(new Mode(1, new int[]{0})), new int[]{1}, new int[]{0}));
        Statement st = new Statement(List.of(new ResourceSpec("r", 1)), List.of(new StockSpec("s", 1)), t, List.of("c"), 20);
        ExecState s = start(new Scenario(st, List.of()));
        assertTrue(s.apply(Action.start("e", 0)).valid());
        assertEquals("STOCK", s.apply(Action.start("a", 0)).reason());
    }
    @Test void annulationEtRetardEtPanne() {
        Scenario sc = new Scenario(EnvTestSupport.tiny(30, List.of("c")), List.of(
            Event.taskDelayed(1, "a", 2), Event.resourceDown(5, "r", 0, 3), Event.taskCancelled(9, "d")));
        ExecState s = start(sc);
        s.apply(Action.start("a", 0));
        s.waitTick(); s.waitTick(); assertFalse(s.isDone(0));  // retard : fin a 2+2 = 4
        s.waitTick(); s.waitTick(); assertTrue(s.isDone(0));
        assertEquals(4, s.t);
        s.apply(Action.start("b", 0));
        s.waitTick();                                            // t=5 : b fini et r tombe a 0
        assertEquals(0, s.capOf(0));
        assertEquals("CAPACITY", s.apply(Action.start("c", 0)).reason());
        s.waitTick(); s.waitTick(); assertEquals(0, s.capOf(0)); // t=7
        s.waitTick(); assertEquals(1, s.capOf(0));               // t=8 : restauree
        assertEquals(ExecState.Outcome.ONGOING, s.outcome());
    }
    @Test void surchargeInterditeWait() {
        Scenario sc = new Scenario(EnvTestSupport.tiny(30, List.of("c")), List.of(Event.resourceDown(1, "r", 0, 4)));
        ExecState s = start(sc);
        s.apply(Action.start("a", 0));
        s.waitTick();
        assertTrue(s.overcommitted());
        ExecState.StepResult r = s.waitTick();
        assertFalse(r.valid()); assertEquals("OVERCOMMITTED", r.reason());
        assertTrue(s.apply(Action.abort("a")).valid());
        assertTrue(s.waitTick().valid());
    }
    @Test void annulationEnCoursEtButEtEcheance() {
        Scenario sc = new Scenario(EnvTestSupport.tiny(6, List.of("c", "d")), List.of(Event.taskCancelled(1, "a"), Event.goalChange(2, List.of(), List.of("d"), 4)));
        ExecState s = start(sc);
        s.apply(Action.start("a", 0)); s.waitTick();            // t=1 : a annulee (abort + void), prerequis de b leves
        assertTrue(s.isVoid(0)); assertFalse(s.isRunning(0));
        assertTrue(s.apply(Action.start("b", 0)).valid());
        s.waitTick();                                            // t=2 : b termine, d retire de l'objectif, echeance 4
        assertEquals(4, s.deadline());
        assertFalse(s.inGoal(s.st.taskIndex("d")));
        assertTrue(s.apply(Action.start("c", 0)).valid());
        s.waitTick();                                            // t=3 : c termine -> succes (dernier evenement a t=2)
        assertEquals(ExecState.Outcome.SUCCESS, s.outcome());
        assertEquals(3, s.finishTime());
    }
    @Test void echecEcheance() {
        ExecState s = start(new Scenario(EnvTestSupport.tiny(2, List.of("c")), List.of()));
        s.waitTick(); s.waitTick(); assertEquals(ExecState.Outcome.ONGOING, s.outcome());
        s.waitTick(); assertEquals(ExecState.Outcome.FAILED, s.outcome());
    }
    @Test void succesAttendLeDernierEvenement() {
        Scenario sc = new Scenario(EnvTestSupport.tiny(20, List.of("d")), List.of(Event.goalChange(5, List.of("c"), List.of(), -1)));
        ExecState s = start(sc);
        s.apply(Action.start("d", 0)); s.waitTick();
        assertEquals(ExecState.Outcome.ONGOING, s.outcome());   // d fini mais un changement d'objectif est encore a venir
        assertTrue(s.apply(Action.start("a", 0)).valid());
    }
}
