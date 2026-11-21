package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/**
 * Bras (d) et (e) pour tout LlmClient (Transformer local ou LLM externe). (d) : objectif + contexte recent (fenetre de lignes de texte).
 * (e) : memoire textuelle (journal + extraction par motifs) + plan textuel produit UNE SEULE FOIS au debut puis conserve dans les prompts.
 * Une sortie non analysable est comptee et remplacee par WAIT.
 */
public final class LlmAgent implements Agent {
    private final String label;
    private final LlmClient client;
    private final PromptBuilder builder;
    private boolean planned;
    private int calls, parseErrors, capped;
    private Statement st;
    private int maxCalls = Integer.MAX_VALUE;
    public LlmAgent maxCalls(int m) { maxCalls = m; return this; }

    public LlmAgent(String label, LlmClient client, boolean memoryArm, int window) { this.label = label; this.client = client; this.builder = new PromptBuilder(memoryArm, window); }
    @Override public String name() { return label; }
    @Override public void begin(Statement s, long seed) { st = s; builder.begin(s); planned = false; calls = 0; parseErrors = 0; capped = 0; }
    @Override public Map<String, Object> diagnostics() {
        return Map.of("calls", calls, "parseErrors", parseErrors, "cappedSteps", capped, "unparsedLines", builder.memory().unparsedLines(), "plan", builder.planText);
    }
    @Override public Action act(Observation obs) {
        if (calls >= maxCalls) { capped++; return Action.WAIT; }
        if (builder.memoryArm && !planned) { planned = true; builder.planText = client.complete(PromptSerializer.plan(st)).trim(); calls++; }
        Prompt p = builder.next(obs);
        calls++;
        Action a = ActionParser.parse(client.complete(p));
        if (a == null) { parseErrors++; return Action.WAIT; }
        return a;
    }
}
