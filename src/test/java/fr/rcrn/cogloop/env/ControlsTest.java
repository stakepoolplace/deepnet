package fr.rcrn.cogloop.env;

import static org.junit.jupiter.api.Assertions.*;

import com.sun.net.httpserver.HttpServer;
import fr.rcrn.cogloop.env.agent.*;
import fr.rcrn.cogloop.env.eval.Stats;
import fr.rcrn.cogloop.env.llm.*;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.junit.jupiter.api.Test;

public class ControlsTest {
    @Test void aleatoireValideNeProduitJamaisDeRejet() {
        for (Instance in : EnvTestSupport.sample(Split.TRAIN, 8, 5, 7, 3)) {
            EpisodeResult r = Episode.run(in.scenario, in.id, new RandomValidAgent(), 2, Renderer.Paraphrases.TRAIN, 1);
            assertEquals(0, r.rejected()); assertNotEquals("STUCK", r.status());
        }
    }
    @Test void gloutonSansRejetEtRecherchePlusFaibleQueExactOffline() {
        for (Instance in : EnvTestSupport.sample(Split.VALIDATION, 8, 8, 10, 6)) {
            EpisodeResult g = Episode.run(in.scenario, in.id, new GreedyAgent(), 1, Renderer.Paraphrases.TRAIN, 1);
            assertEquals(0, g.rejected());
            if (g.success()) assertTrue(g.finishTime() >= in.optimum, "aucun agent en ligne ne bat l'optimum retrospectif");
            EpisodeResult s = Episode.run(in.scenario, in.id, new SearchAgent(5000), 1, Renderer.Paraphrases.TRAIN, 1);
            if (s.success()) assertTrue(s.finishTime() >= in.optimum);
            assertTrue(s.evaluations() <= 5000 + 100, "budget total respecte (a une expansion pres) : " + s.evaluations());
        }
    }
    @Test void aucuneActionRejeteeAvecBudgetConfortable() {
        for (Instance in : EnvTestSupport.sample(Split.VALIDATION, 8, 8, 10, 8)) {
            EpisodeResult s = Episode.run(in.scenario, in.id, new SearchAgent(50000), 1, Renderer.Paraphrases.TRAIN, 1);
            assertEquals(0, s.rejected(), in.id);
        }
    }
    @Test void wilson() {
        double[] w = Stats.wilson(50, 100);
        assertEquals(0.4038, w[0], 1e-3); assertEquals(0.5962, w[1], 1e-3);
        assertEquals(0.0, Stats.wilson(0, 10)[0], 1e-9); assertTrue(Stats.wilson(0, 10)[1] > 0.2);
        assertEquals(1.0, Stats.wilson(10, 10)[1], 1e-9);
    }
    @Test void parseurDActions() {
        assertEquals(Action.WAIT, ActionParser.parse("je pense WAIT."));
        assertEquals(Action.start("bako", 1), ActionParser.parse("START bako 1"));
        assertEquals(Action.start("bako", 1), ActionParser.parse("start bako mode 1"));
        assertEquals(Action.abort("bako"), ActionParser.parse("ABORT bako"));
        assertNull(ActionParser.parse("rien d'utile")); assertNull(ActionParser.parse(""));
    }
    @Test void modeASecEnregistreLesPromptsEtRepondWait() {
        Instance in = EnvTestSupport.sample(Split.VALIDATION, 1, 8, 9, 10).get(0);
        for (boolean mem : new boolean[]{false, true}) {
            DryRunClient dry = new DryRunClient();
            LlmAgent a = new LlmAgent("DRY", dry, mem, 12).maxCalls(30);
            EpisodeResult r = Episode.run(in.scenario, in.id, a, 1, Renderer.Paraphrases.TRAIN, 1);
            assertFalse(r.success());
            assertFalse(dry.recorded.isEmpty());
            assertEquals(mem, dry.recorded.get(0).kind().equals("PLAN"));
            for (Prompt p : dry.recorded) assertFalse(p.text().contains("optimum"));
        }
    }
    @Test void ollamaClientContraintEtComptabiliseSurServeurSimule() throws Exception {
        HttpServer srv = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        List<String> bodies = new ArrayList<>();
        srv.createContext("/api/chat", ex -> {
            bodies.add(new String(ex.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            String resp = bodies.size() == 1 ? "{\"message\":{\"content\":\"{\\\"plan\\\":[{\\\"task\\\":\\\"bako\\\",\\\"mode\\\":0}]}\"},\"prompt_eval_count\":10,\"eval_count\":5}"
                : bodies.size() == 2 ? "{\"message\":{\"content\":\"{\\\"action\\\":\\\"START\\\",\\\"task\\\":\\\"bako\\\",\\\"mode\\\":1}\"},\"prompt_eval_count\":20,\"eval_count\":6}"
                : "{\"message\":{\"content\":\"pas du json\"},\"prompt_eval_count\":1,\"eval_count\":1}";
            byte[] b = resp.getBytes(StandardCharsets.UTF_8); ex.sendResponseHeaders(200, b.length);
            try (OutputStream o = ex.getResponseBody()) { o.write(b); } });
        srv.start();
        try {
            OllamaLlmClient c = new OllamaLlmClient("http://127.0.0.1:" + srv.getAddress().getPort(), "m", 4096, 42, "0");
            Instance in = EnvTestSupport.sample(Split.VALIDATION, 1, 8, 9, 10).get(0);
            assertEquals("bako 0", c.complete(PromptSerializer.plan(in.statement())));
            assertEquals("START bako 1", c.complete(PromptSerializer.action(in.statement(), 0, false, List.of(), List.of(), "", null)));
            assertEquals("", c.complete(PromptSerializer.action(in.statement(), 0, false, List.of(), List.of(), "", null)));
            assertEquals(3, c.calls); assertEquals(31, c.promptTokens); assertEquals(12, c.evalTokens); assertEquals(1, c.invalid);
            assertTrue(bodies.get(0).contains("\"think\":false") && bodies.get(0).contains("\"temperature\":0") && bodies.get(0).contains("\"seed\":42"));
            assertTrue(bodies.get(1).contains("\"enum\":[\"START\",\"ABORT\",\"WAIT\"]"));
            for (TaskSpec t : in.statement().tasks()) assertTrue(bodies.get(1).contains("\"" + t.id() + "\""));
        } finally { srv.stop(0); }
    }
    @Test void formatLocalAliasInversible() {
        Instance in = EnvTestSupport.sample(Split.TRAIN, 1, 5, 6, 12).get(0);
        LocalFormat f = new LocalFormat(in.statement(), 5);
        for (TaskSpec t : in.statement().tasks()) assertEquals(t.id(), f.original(f.a(t.id())));
        Prompt p = PromptSerializer.plan(in.statement());
        String enc = f.encode(p);
        for (TaskSpec t : in.statement().tasks()) assertFalse(Arrays.asList(enc.split(" ")).contains(t.id()), "identifiants reels absents de l'entree du modele");
        assertFalse(enc.toLowerCase().contains("optimum"));
    }
}
