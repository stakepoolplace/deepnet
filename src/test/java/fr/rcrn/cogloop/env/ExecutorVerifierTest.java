package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.cogloop.env.agent.*;
import java.util.*;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;

/** Executeur exact vs recalcul independant (Verifier) sur des episodes complets d'agents varies, y compris actions rejetees. */
public class ExecutorVerifierTest {
    @Test void executeurEgalRecalculIndependant() {
        List<Instance> all = new ArrayList<>();
        all.addAll(EnvTestSupport.sample(Split.TRAIN, 12, 4, 7, 11));
        all.addAll(EnvTestSupport.sample(Split.VALIDATION, 8, 8, 10, 12));
        Map<String, Supplier<Agent>> agents = new LinkedHashMap<>();
        agents.put("random", RandomValidAgent::new); agents.put("rfoc", RandomFocusedAgent::new); agents.put("greedy", GreedyAgent::new);
        agents.put("s150", () -> new SearchAgent(150)); agents.put("s2000", () -> new SearchAgent(2000));
        agents.put("chaotic", () -> new Agent() { // agent qui tente aussi des actions ILLEGALES : l'executeur doit les rejeter exactement comme le recalcul
            Random r; Statement st;
            public String name() { return "chaotic"; }
            public void begin(Statement s, long seed) { st = s; r = new Random(seed); }
            public Action act(Observation o) {
                int k = r.nextInt(4);
                String t = st.tasks().get(r.nextInt(st.tasks().size())).id();
                return k == 0 ? Action.WAIT : k == 1 ? Action.start(t, r.nextInt(3)) : k == 2 ? Action.abort(t) : o.legalActions().get(0);
            } });
        int checked = 0, rejectedSeen = 0;
        for (Instance in : all) for (var e : agents.entrySet()) for (int seed = 1; seed <= 2; seed++) {
            EpisodeResult r = Episode.run(in.scenario, in.id, e.getValue().get(), seed, Renderer.Paraphrases.TRAIN, 5);
            Verifier.Verdict v = Verifier.verify(in.scenario, r.log(), r.success(), r.finishTime(), !r.status().equals("STUCK"));
            assertTrue(v.consistent(), e.getKey() + " " + in.id + " : " + v.discrepancies());
            checked++; rejectedSeen += r.rejected();
        }
        assertTrue(checked > 100);
        assertTrue(rejectedSeen > 0, "le test doit exercer des rejets");
    }
}
