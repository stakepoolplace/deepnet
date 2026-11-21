package fr.rcrn.cogloop.env.llm;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.*;
import fr.rcrn.cogloop.env.*;
import java.io.IOException;
import java.net.URI;
import java.net.http.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.time.Duration;
import java.util.*;

/**
 * Client Ollama (/api/chat, java.net.http). Determinisme : temperature 0, graine fixe, think=false, sortie contrainte par schema JSON
 * (grammaire : verbe, identifiant de tache de l'enonce, mode entier ; AUCUN test de legalite, l'executeur reste le seul verificateur).
 * Une reponse invalide (HTTP, JSON, champ manquant) renvoie "" : comptee comme erreur de format par LlmAgent, jamais corrigee.
 * Journalise chaque prompt et chaque reponse (JSONL). Mesure appels, jetons et secondes.
 */
public final class OllamaLlmClient implements LlmClient {
    private static final ObjectMapper M = new ObjectMapper();
    private final String base, model, keepAlive;
    private final int numCtx, seed;
    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    private Path logFile;
    private String context = "";
    public long calls, promptTokens, evalTokens, invalid, httpErrors;
    public double seconds;

    public OllamaLlmClient(String base, String model, int numCtx, int seed, String keepAlive) {
        this.base = base.replaceAll("/+$", ""); this.model = model; this.numCtx = numCtx; this.seed = seed; this.keepAlive = keepAlive;
    }
    public static OllamaLlmClient fromEnvironment() {
        String b = System.getenv("COGLOOP_OLLAMA_URL"), m = System.getenv("COGLOOP_OLLAMA_MODEL");
        return new OllamaLlmClient(b == null ? "http://localhost:11434" : b, m == null ? "gemma4:e4b" : m, 16384, 42, "10m");
    }
    public void setLog(Path f) { this.logFile = f; }
    public void setContext(String c) { this.context = c; }
    @Override public String name() { return "OLLAMA:" + model; }

    static ObjectNode schema(Statement st, boolean plan) {
        ObjectNode root = M.createObjectNode(); root.put("type", "object");
        ArrayNode ids = M.createArrayNode(); int maxModes = 1;
        for (TaskSpec t : st.tasks()) { ids.add(t.id()); maxModes = Math.max(maxModes, t.modes().size()); }
        ObjectNode task = M.createObjectNode(); task.put("type", "string"); task.set("enum", ids);
        ObjectNode mode = M.createObjectNode(); mode.put("type", "integer"); mode.put("minimum", 0); mode.put("maximum", maxModes - 1);
        ObjectNode props = root.putObject("properties");
        if (plan) {
            ObjectNode item = M.createObjectNode(); item.put("type", "object");
            item.putObject("properties").set("task", task); ((ObjectNode) item.get("properties")).set("mode", mode);
            item.putArray("required").add("task").add("mode");
            ObjectNode arr = props.putObject("plan"); arr.put("type", "array"); arr.set("items", item);
            root.putArray("required").add("plan");
        } else {
            ObjectNode act = props.putObject("action"); act.put("type", "string"); act.putArray("enum").add("START").add("ABORT").add("WAIT");
            props.set("task", task); props.set("mode", mode);
            root.putArray("required").add("action");
        }
        return root;
    }

    @Override public synchronized String complete(Prompt p) {
        boolean plan = p.kind().equals("PLAN");
        String text = p.text() + (plan ? "\nReponds en JSON : {\"plan\":[{\"task\":...,\"mode\":...}, ...]}."
                : "\nReponds en JSON : {\"action\":\"START\"|\"ABORT\"|\"WAIT\",\"task\":<id>,\"mode\":<entier>} (task/mode omis pour WAIT).");
        String raw = "", out = ""; long pt = 0, et = 0; double sec = 0; String err = null;
        long t0 = System.nanoTime();
        try {
            ObjectNode body = M.createObjectNode();
            body.put("model", model); body.put("stream", false); body.put("think", false); body.put("keep_alive", keepAlive);
            body.putArray("messages").addObject().put("role", "user").put("content", text);
            body.set("format", schema(p.statement(), plan));
            ObjectNode opt = body.putObject("options"); opt.put("temperature", 0); opt.put("seed", seed); opt.put("num_ctx", numCtx); opt.put("num_predict", plan ? 600 : 80);
            HttpRequest rq = HttpRequest.newBuilder(URI.create(base + "/api/chat")).timeout(Duration.ofMinutes(15)).header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(M.writeValueAsString(body), StandardCharsets.UTF_8)).build();
            HttpResponse<String> r = http.send(rq, HttpResponse.BodyHandlers.ofString());
            JsonNode n = M.readTree(r.body());
            raw = n.path("message").path("content").asText("");
            pt = n.path("prompt_eval_count").asLong(0); et = n.path("eval_count").asLong(0);
            if (r.statusCode() != 200) { err = "HTTP " + r.statusCode(); httpErrors++; }
            else out = convert(raw, plan);
        } catch (Exception e) { err = e.toString(); httpErrors++; }
        sec = (System.nanoTime() - t0) / 1e9;
        calls++; promptTokens += pt; evalTokens += et; seconds += sec;
        if (out.isEmpty() && !(plan && raw.contains("\"plan\""))) invalid++;
        log(p, text, raw, out, pt, et, sec, err);
        return out;
    }

    /** JSON -> texte d'action ("START t m" / "ABORT t" / "WAIT") ou plan ("t m t m ..."). "" si invalide. */
    static String convert(String raw, boolean plan) {
        try {
            JsonNode n = M.readTree(raw);
            if (plan) {
                StringBuilder sb = new StringBuilder();
                for (JsonNode it : n.path("plan")) sb.append(it.path("task").asText()).append(' ').append(it.path("mode").asInt(0)).append(' ');
                return sb.toString().trim();
            }
            String a = n.path("action").asText("");
            switch (a) {
                case "WAIT": return "WAIT";
                case "ABORT": return n.has("task") ? "ABORT " + n.get("task").asText() : "";
                case "START": return n.has("task") ? "START " + n.get("task").asText() + " " + n.path("mode").asInt(0) : "";
                default: return "";
            }
        } catch (Exception e) { return ""; }
    }

    private void log(Prompt p, String prompt, String raw, String out, long pt, long et, double sec, String err) {
        if (logFile == null) return;
        try {
            ObjectNode o = M.createObjectNode();
            o.put("ctx", context); o.put("kind", p.kind()); o.put("time", p.time()); o.put("prompt", prompt); o.put("response", raw); o.put("parsed", out);
            o.put("promptTokens", pt); o.put("evalTokens", et); o.put("seconds", sec); if (err != null) o.put("error", err);
            Files.writeString(logFile, M.writeValueAsString(o) + "\n", StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) { /* journal best-effort */ }
    }

    /** Libere le modele (keep_alive 0). */
    public void unload() {
        try {
            ObjectNode body = M.createObjectNode(); body.put("model", model); body.put("keep_alive", 0);
            http.send(HttpRequest.newBuilder(URI.create(base + "/api/generate")).timeout(Duration.ofSeconds(60)).header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(M.writeValueAsString(body))).build(), HttpResponse.BodyHandlers.discarding());
        } catch (Exception e) { /* ignore */ }
    }
}
