package fr.rcrn.cogloop.env.llm;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/** Mode a sec : enregistre les prompts, ne repond jamais autre chose que "WAIT" (aucun LLM n'est appele ; les resultats sont NON EXECUTES). */
public final class DryRunClient implements LlmClient {
    public final List<Prompt> recorded = new ArrayList<>();
    @Override public String name() { return "DRY_RUN"; }
    @Override public String complete(Prompt p) { recorded.add(p); return p.kind().equals("PLAN") ? "" : "WAIT"; }
    public void dump(Path file) throws IOException {
        StringBuilder sb = new StringBuilder();
        for (Prompt p : recorded) sb.append("=== ").append(p.kind()).append(" t=").append(p.time()).append(" ===\n").append(p.text()).append("\n");
        Files.writeString(file, sb.toString());
    }
}
