package fr.rcrn.cogloop.bridge;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.*;
import fr.rcrn.cogloop.state.CognitiveState;
import fr.rcrn.cogloop.state.FactItem;
import fr.rcrn.cogloop.state.Proposition;
import java.util.*;
import org.junit.jupiter.api.Test;

/** Pont cogloop.env -> CognitiveState : codec, reconstruction exacte, retention apres changement de but, contraintes, integrite, limites. */
public class EventBridgeTest {
    private static List<Instance> instances() {
        List<Instance> l = new ArrayList<>();
        for (Split sp : List.of(Split.TRAIN, Split.VALIDATION)) {
            Generator.Spec spec = new Generator.Spec(sp).sizes(4, 7).slack(0.3);
            Set<Long> seen = new HashSet<>();
            for (int i = 0; i < 14; i++) { Instance in = Generator.generate(spec, 424242L, i, seen); seen.add(in.signature); l.add(in); }
        }
        return l;
    }

    /** Agent espion : alimente pont + lecteur avec l'observation (flux seulement) et compare a l'etat exact. */
    private static final class Spy implements Agent {
        final Agent inner; EventBridge bridge; StateReader reader; Statement st;
        int compared = 0, goalChanges = 0, constraintSeen = 0;
        final List<String> problems = new ArrayList<>();
        Spy(Agent inner) { this.inner = inner; }
        public String name() { return "spy"; }
        public void begin(Statement s, long seed) { inner.begin(s, seed); st = s; bridge = new EventBridge(s); reader = new StateReader(s); }
        public Action act(Observation obs) {
            Set<String> factsBefore = new HashSet<>();
            for (FactItem f : bridge.state().facts()) factsBefore.add(f.proposition().name());
            bridge.feed(obs);
            StateView mine = reader.view(bridge.state(), obs.time), exact = obs.state();
            boolean ok = mine.time() == exact.time() && mine.deadline() == exact.deadline() && mine.done().equals(exact.done()) && mine.voided().equals(exact.voided())
                    && mine.running().equals(exact.running()) && mine.stock().equals(exact.stock()) && mine.capacity().equals(exact.capacity())
                    && mine.usage().equals(exact.usage()) && new HashSet<>(mine.goal()).equals(new HashSet<>(exact.goal())) && mine.overcommitted() == exact.overcommitted()
                    && mine.delays().equals(exact.delays()) && mine.restoreAt().equals(exact.restoreAt());
            if (!ok) problems.add("t=" + obs.time + " vue divergente : " + mine + " <> " + exact);
            compared++;
            for (Event e : obs.events) if (e.type == EventType.GOAL_CHANGE) {
                goalChanges++;
                // retention : aucun fait anterieur n'a disparu
                Set<String> after = new HashSet<>();
                for (FactItem f : bridge.state().facts()) after.add(f.proposition().name());
                if (!after.containsAll(factsBefore)) problems.add("fait perdu apres changement de but");
            }
            if (!bridge.state().constraints().isEmpty()) constraintSeen++;
            List<String> viol = bridge.state().checkIntegrity();
            if (!viol.isEmpty()) problems.add("integrite : " + viol);
            return inner.act(obs);
        }
    }

    @Test void reconstructionExacteEtRetentionSurDesEpisodesComplets() {
        int compared = 0, goalChanges = 0, constraints = 0;
        for (Instance in : instances()) for (Supplier a : List.<Supplier>of(GreedyAgent::new, RandomFocusedAgent::new, () -> new SearchAgent(300))) {
            Spy spy = new Spy((Agent) a.get());
            Episode.run(in.scenario, in.id, spy, 3, Renderer.Paraphrases.TRAIN, 5);
            assertTrue(spy.problems.isEmpty(), in.id + " : " + spy.problems.stream().limit(3).toList());
            compared += spy.compared; goalChanges += spy.goalChanges; constraints += spy.constraintSeen;
        }
        assertTrue(compared > 500);
        assertTrue(goalChanges > 3, "le test doit exercer des changements de but");
        assertTrue(constraints > 3, "le test doit exercer des contraintes de ressource");
    }
    private interface Supplier extends java.util.function.Supplier<Object> { }

    @Test void codecReversible() {
        List<Event> evs = List.of(Event.taskStarted(3, "a", 1), Event.taskCompleted(4, "a"), Event.taskAborted(5, "b", "ACTION"), Event.taskCancelled(6, "c"),
                Event.taskDelayed(7, "d", 2), Event.resourceDown(8, "r", 1, 3), Event.resourceUp(11, "r", 2), Event.goalChange(9, List.of("x", "y"), List.of("z"), 30),
                Event.goalChange(9, List.of(), List.of("z"), -1), Event.rejected(2, "PREREQ_MISSING", Action.start("q", 1)), Event.rejected(2, "OVERCOMMITTED", Action.WAIT));
        int n = 0;
        for (Event e : evs) {
            Proposition p = EventCodec.encode(e, n++);
            Event back = EventCodec.decode(p);
            assertEquals(e.type, back.type); assertEquals(e.time, back.time);
            if (e.type != EventType.ACTION_REJECTED) assertEquals(e, back, p.name());
            assertEquals(n - 1, EventCodec.sequence(p));
        }
    }

    @Test void deuxEvenementsIdentiquesRestentDeuxFaits() {
        Statement st = fr.rcrn.cogloop.ctrl.CtrlBridgeFixtures.tiny(20, List.of("c"));
        EventBridge b = new EventBridge(st);
        b.feed(1, List.of(Event.taskDelayed(1, "d", 1), Event.taskDelayed(1, "d", 1)));
        assertEquals(2, b.state().facts().size());
    }

    @Test void butRemplaceSansEffacerLesFaits() {
        Statement st = fr.rcrn.cogloop.ctrl.CtrlBridgeFixtures.tiny(30, List.of("c"));
        EventBridge b = new EventBridge(st);
        b.feed(1, List.of(Event.taskStarted(1, "a", 0)));
        b.feed(3, List.of(Event.taskCompleted(3, "a")));
        assertEquals(List.of("c"), EventBridge.goalTasks(b.state()));
        int before = b.state().facts().size();
        b.feed(4, List.of(Event.goalChange(4, List.of("d"), List.of("c"), 40)));
        assertEquals(List.of("d"), EventBridge.goalTasks(b.state()));
        assertEquals(before + 1, b.state().facts().size());          // les faits valides survivent, plus le fait du changement
        assertTrue(b.state().isEstablishedFact(new Proposition("a", "completed", "t=3;n=1")));
        assertEquals(40, b.deadline());
        assertEquals(1, b.state().goalStack().size());   // un seul but actif (le precedent est invalide dans le graphe)
        assertEquals("complete:d", b.state().activeGoal().id());
    }

    @Test void baisseDeCapaciteEstUneContrainteRetireeALaRestauration() {
        Statement st = fr.rcrn.cogloop.ctrl.CtrlBridgeFixtures.tiny(30, List.of("c"));
        EventBridge b = new EventBridge(st);
        b.feed(2, List.of(Event.resourceDown(2, "r", 0, 3)));
        assertEquals(Set.of("resource_down:r"), b.state().constraints());
        b.feed(5, List.of(Event.resourceUp(5, "r", 1)));
        assertTrue(b.state().constraints().isEmpty());
    }

    @Test void annulationRetireLeBut() {
        Statement st = fr.rcrn.cogloop.ctrl.CtrlBridgeFixtures.tiny(30, List.of("c", "d"));
        EventBridge b = new EventBridge(st);
        b.feed(2, List.of(Event.taskCancelled(2, "d")));
        assertEquals(List.of("c"), EventBridge.goalTasks(b.state()));
    }

    @Test void limitesDeRessourcesFaisantFoi() {
        Statement st = fr.rcrn.cogloop.ctrl.CtrlBridgeFixtures.tiny(30, List.of("c"));
        EventBridge b = new EventBridge(st, new CognitiveState.Limits(1000, 5, 10, 1000));
        assertThrows(IllegalStateException.class, () -> { for (int i = 0; i < 10; i++) b.feed(i, List.of(Event.taskDelayed(i, "d", 1))); });
    }

    @Test void lePontNeLitNiEtatExactNiLegalite() {
        Statement st = fr.rcrn.cogloop.ctrl.CtrlBridgeFixtures.tiny(30, List.of("c"));
        EventBridge b = new EventBridge(st);
        Observation blind = new Observation(1, true, List.of(Event.taskStarted(1, "a", 0)), null, () -> { throw new IllegalStateException("legal"); }, null, 0L);
        b.feed(blind);   // ne doit lever aucune exception : seuls time/events sont lus
        assertEquals(1, b.state().facts().size());
    }
}
