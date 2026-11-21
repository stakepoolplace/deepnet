package fr.rcrn.cogloop.env.eval;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.llm.*;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/**
 * Evaluation REELLE des bras (d) "LLM seul, objectif + contexte" et (e) "LLM avec memoire et planification textuelles" via Ollama
 * (modele par defaut qwen2.5:3b ; COGLOOP_OLLAMA_MODEL pour un autre). Temperature 0, graine 42, think=false, sortie JSON contrainte.
 * Commandes : timing | run <jeu:VAL_CAL|TEST> <n> [d|e|de] | reprise automatique (episodes deja journalises ignores).
 * Journaux : experiments/cogloop/env/llm_logs/ (prompts + reponses) ; resultats : results/llm_*.
 */
public final class LlmEvalMain {
    static final Path LOGS = Paths.get("experiments/cogloop/env/llm_logs"), OUT = EvalMain.OUT;
    static final int WINDOW = 12, MAX_CALLS = 250;
    static final ObjectMapper M = new ObjectMapper();

    public static void main(String[] a) throws Exception {
        Files.createDirectories(LOGS); Files.createDirectories(OUT);
        OllamaLlmClient client = OllamaLlmClient.fromEnvironment();
        String model = client.name().substring("OLLAMA:".length()).replace(':', '_');
        try {
            if (a[0].equals("timing")) timing(client, model);
            else run(client, model, a[1], Integer.parseInt(a[2]), a.length > 3 ? a[3] : "de");
        } finally { client.unload(); }
    }

    static Agent arm(OllamaLlmClient c, boolean mem, String model) {
        return new LlmAgent((mem ? "LLM_MEMOIRE_PLAN(" : "LLM_SEUL(") + model + ")", c, mem, WINDOW).maxCalls(MAX_CALLS);
    }

    /** Debit sur 5 episodes de DEVELOPPEMENT (graine de generation 9, jamais utilisee par les jeux) : fixe n avant l'evaluation. */
    static void timing(OllamaLlmClient c, String model) throws IOException {
        Properties p = EvalMain.chosen();
        int n = Integer.parseInt(p.getProperty("testN")); double slack = Double.parseDouble(p.getProperty("slack"));
        Generator.Spec sp = new Generator.Spec(Split.VALIDATION).sizes(n, n + 1).slack(slack).families(Family.CHAIN_FORK, Family.LAYERED, Family.DIAMOND, Family.INTREE);
        c.setLog(LOGS.resolve("timing_dev_" + model + ".jsonl"));
        StringBuilder sb = new StringBuilder("arm;episode;success;status;steps;calls;seconds;promptTokens;evalTokens;parseErrors;rejected\n");
        for (boolean mem : new boolean[]{false, true}) {
            for (int i = 0; i < 5; i++) {
                Instance in = Generator.generate(sp, 9, 100 + i, new HashSet<>());
                long c0 = c.calls, p0 = c.promptTokens, e0 = c.evalTokens; double s0 = c.seconds;
                Agent ag = arm(c, mem, model);
                c.setContext("dev/" + (mem ? "e" : "d") + "/" + in.id);
                EpisodeResult r = Episode.run(in.scenario, in.id, ag, 1, Renderer.Paraphrases.TRAIN, 7001);
                sb.append(String.format(Locale.ROOT, "%s;%s;%b;%s;%d;%d;%.1f;%d;%d;%s;%d%n", ag.name(), in.id, r.success(), r.status(), r.decisionSteps(), c.calls - c0, c.seconds - s0,
                    c.promptTokens - p0, c.evalTokens - e0, ag.diagnostics().get("parseErrors"), r.rejected()));
            }
        }
        Files.writeString(OUT.resolve("llm_timing_dev_" + model + ".csv"), sb.toString());
        System.out.println(sb);
    }

    static void run(OllamaLlmClient c, String model, String set, int n, String arms) throws IOException {
        Properties p = EvalMain.chosen();
        int tier = Integer.parseInt(p.getProperty("testN")); double slack = Double.parseDouble(p.getProperty("slack"));
        List<Instance> all = EvalMain.buildSets(tier, slack).get(set);
        List<Instance> inst = all.subList(0, Math.min(n, all.size()));
        for (boolean mem : new boolean[]{false, true}) {
            if (!arms.contains(mem ? "e" : "d")) continue;
            String tag = (mem ? "e" : "d") + "_" + set + "_" + model;
            Path jl = OUT.resolve("llm_episodes_" + tag + ".jsonl");
            c.setLog(LOGS.resolve("prompts_" + tag + ".jsonl"));
            Set<String> done = new HashSet<>();
            if (Files.exists(jl)) for (String l : Files.readAllLines(jl)) done.add(M.readTree(l).get("instance").asText());
            for (Instance in : inst) {
                if (done.contains(in.id)) continue;
                Agent ag = arm(c, mem, model);
                c.setContext(tag + "/" + in.id);
                long c0 = c.calls, p0 = c.promptTokens, e0 = c.evalTokens; double s0 = c.seconds;
                EpisodeResult r = Episode.run(in.scenario, in.id, ag, 1, Renderer.Paraphrases.TRAIN, 7001);
                Verifier.Verdict v = Verifier.verify(in.scenario, r.log(), r.success(), r.finishTime(), !r.status().equals("STUCK"));
                ObjectNode o = M.createObjectNode();
                o.put("instance", in.id); o.put("family", in.family.name()); o.put("nNeeded", in.nNeeded); o.put("status", r.status()); o.put("success", r.success());
                o.put("finish", r.finishTime()); o.put("optimum", in.optimum); o.put("deadline", r.deadline()); o.put("steps", r.decisionSteps()); o.put("actions", r.actionCost());
                o.put("waits", r.waits()); o.put("rejected", r.rejected()); o.put("interruption", r.hasInterruption()); o.put("goalChange", r.hasGoalChange());
                o.put("calls", c.calls - c0); o.put("promptTokens", c.promptTokens - p0); o.put("evalTokens", c.evalTokens - e0); o.put("seconds", c.seconds - s0);
                o.put("parseErrors", (Integer) ag.diagnostics().get("parseErrors")); o.put("cappedSteps", (Integer) ag.diagnostics().get("cappedSteps"));
                o.put("verifierConsistent", v.consistent());
                o.put("plan", String.valueOf(ag.diagnostics().get("plan")));
                Map<String, Integer> reasons = new TreeMap<>();
                for (EpisodeResult.LogEntry e : r.log()) if (!e.accepted()) reasons.merge(e.reason(), 1, Integer::sum);
                o.put("rejectReasons", reasons.toString());
                Files.writeString(jl, M.writeValueAsString(o) + "\n", StandardOpenOption.CREATE, StandardOpenOption.APPEND);
                System.out.printf("%s %s success=%b status=%s calls=%d rej=%d %.0fs%n", tag, in.id, r.success(), r.status(), c.calls - c0, r.rejected(), c.seconds - s0);
            }
        }
    }
}
