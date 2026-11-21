package fr.rcrn.cogloop.env.llm;

/** Client de langage. Retourne du texte brut (une action "START t m" / "ABORT t" / "WAIT", ou un plan textuel). */
public interface LlmClient {
    String name();
    String complete(Prompt prompt);
}
