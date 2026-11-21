package fr.rcrn.cogloop.env.llm;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.net.URI;
import java.net.http.*;
import java.time.Duration;
import java.util.*;

/**
 * Client externe compatible "chat completions" (JSON). N'est cree que si COGLOOP_LLM_ENDPOINT est defini
 * (COGLOOP_LLM_MODEL, COGLOOP_LLM_KEY optionnels). Sinon les bras LLM externes sont NON EXECUTES.
 */
public final class HttpLlmClient implements LlmClient {
    private final String endpoint, model, key;
    private final HttpClient http = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(10)).build();
    private static final ObjectMapper MAPPER = new ObjectMapper();

    public HttpLlmClient(String endpoint, String model, String key) { this.endpoint = endpoint; this.model = model; this.key = key; }

    public static Optional<LlmClient> fromEnvironment() {
        String ep = System.getenv("COGLOOP_LLM_ENDPOINT");
        if (ep == null || ep.isBlank()) return Optional.empty();
        String m = System.getenv("COGLOOP_LLM_MODEL"), k = System.getenv("COGLOOP_LLM_KEY");
        return Optional.of(new HttpLlmClient(ep, m == null ? "default" : m, k));
    }
    @Override public String name() { return "HTTP:" + model; }
    @Override public String complete(Prompt p) {
        try {
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("model", model); body.put("temperature", 0);
            body.put("messages", List.of(Map.of("role", "user", "content", p.text())));
            HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(endpoint)).timeout(Duration.ofSeconds(120)).header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(MAPPER.writeValueAsString(body)));
            if (key != null && !key.isBlank()) rb.header("Authorization", "Bearer " + key);
            HttpResponse<String> r = http.send(rb.build(), HttpResponse.BodyHandlers.ofString());
            JsonNode n = MAPPER.readTree(r.body());
            return n.path("choices").path(0).path("message").path("content").asText("");
        } catch (Exception e) { return ""; }
    }
}
