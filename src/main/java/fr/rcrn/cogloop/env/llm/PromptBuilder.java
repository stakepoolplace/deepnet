package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/**
 * Construit les prompts des bras (d) et (e) a partir de l'enonce et du flux d'observations. Etat interne : historique de lignes de texte ;
 * pour (e), un journal + extraction par motifs (TextMemory). N'utilise JAMAIS Observation.state() ni le scenario.
 */
public final class PromptBuilder {
    public final boolean memoryArm;
    public final int window;
    private Statement st;
    private final List<String> history = new ArrayList<>();
    private TextMemory memory;
    public String planText = "";

    public PromptBuilder(boolean memoryArm, int window) { this.memoryArm = memoryArm; this.window = window; }

    public void begin(Statement s) { st = s; history.clear(); memory = new TextMemory(s); planText = ""; }
    public TextMemory memory() { return memory; }

    public Prompt next(Observation obs) {
        List<String> lines = obs.textLines();
        history.addAll(lines);
        memory.append(obs.time, lines);
        if (!memoryArm) {
            List<String> w = history.subList(Math.max(0, history.size() - window), history.size());
            return PromptSerializer.action(st, obs.time, false, new ArrayList<>(w), List.of(), "", null);
        }
        StateView v = memory.view();
        return PromptSerializer.action(st, obs.time, true, new ArrayList<>(lines), summary(v), planText, v);
    }

    public static List<String> summary(StateView v) {
        List<String> l = new ArrayList<>();
        l.add("Temps " + v.time() + " ; echeance " + v.deadline() + ".");
        l.add("Objectif en cours : " + (v.goal().isEmpty() ? "aucun" : String.join(", ", v.goal())) + ".");
        l.add("Termine : " + (v.done().isEmpty() ? "rien" : String.join(", ", v.done())) + ".");
        if (!v.voided().isEmpty()) l.add("Annulees : " + String.join(", ", v.voided()) + ".");
        StringBuilder r = new StringBuilder("En cours : ");
        if (v.running().isEmpty()) r.append("rien");
        for (StateView.Running x : v.running()) r.append(x.task()).append(" (mode ").append(x.mode()).append(", reste ").append(x.remaining()).append(") ; ");
        l.add(r.append(".").toString());
        StringBuilder c = new StringBuilder("Capacites : ");
        for (Map.Entry<String, Integer> e : v.capacity().entrySet()) c.append(e.getKey()).append("=").append(e.getValue()).append(" (utilise ").append(v.usage().get(e.getKey())).append(") ; ");
        l.add(c.toString());
        StringBuilder s = new StringBuilder("Stocks : ");
        for (Map.Entry<String, Integer> e : v.stock().entrySet()) s.append(e.getKey()).append("=").append(e.getValue()).append(" ; ");
        l.add(s.toString());
        if (!v.delays().isEmpty()) { StringBuilder d = new StringBuilder("Retards : "); v.delays().forEach((k, x) -> d.append(k).append("+").append(x).append(" ; ")); l.add(d.toString()); }
        if (!v.restoreAt().isEmpty()) { StringBuilder d = new StringBuilder("Restauration prevue : "); v.restoreAt().forEach((k, x) -> d.append(k).append("@").append(x).append(" ; ")); l.add(d.toString()); }
        return l;
    }
}
