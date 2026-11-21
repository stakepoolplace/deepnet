package fr.rcrn.cogloop.state;

/**
 * Mode à sec SANS RÉSEAU : renvoie, de façon déterministe, une ligne CLAIM par ligne FACT/HYP du prompt, et
 * (si demandé) une affirmation INVENTÉE pour exercer le chemin « la phrase n'est pas un fait ».
 */
public final class DryRunLlmClient implements LlmClient {
    private final boolean hallucinate;
    public int calls = 0;

    public DryRunLlmClient(boolean hallucinate) { this.hallucinate = hallucinate; }

    @Override
    public String complete(String prompt) {
        calls++;
        StringBuilder sb = new StringBuilder("Voici l'état tel que je le comprends.\n");
        String first = null;
        for (String line : prompt.split("\n")) {
            if (line.startsWith("FACT ") || line.startsWith("HYP ")) {
                String body = line.substring(line.indexOf(' ') + 1);
                sb.append("CLAIM ").append(body).append('\n');
                if (first == null) first = body;
            }
        }
        if (hallucinate && first != null) {
            String[] p = first.split("\\|");
            sb.append("CLAIM ").append(p[0]).append('|').append(p[1]).append("|invente_").append(Math.abs(prompt.hashCode()) % 1000).append('\n');
        }
        return sb.toString();
    }
}
