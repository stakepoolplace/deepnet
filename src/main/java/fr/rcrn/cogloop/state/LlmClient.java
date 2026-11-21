package fr.rcrn.cogloop.state;

/** Client de modèle de langage. Aucune implémentation réseau dans ce paquet. */
public interface LlmClient {
    String complete(String prompt);
}
