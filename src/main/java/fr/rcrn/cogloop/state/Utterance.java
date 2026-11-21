package fr.rcrn.cogloop.state;

import java.util.List;

/** Phrase produite + propositions structurées qu'elle affirme (interface STRUCTURÉE, pas de latent partagé). */
public record Utterance(String text, List<Proposition> claims) {
    public Utterance { claims = List.copyOf(claims); }
}
