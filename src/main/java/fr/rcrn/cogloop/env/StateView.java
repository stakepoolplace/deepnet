package fr.rcrn.cogloop.env;

import java.util.*;

/**
 * Instantane immuable et exact de l'etat d'execution (aucune information sur le futur non annonce ni sur la solution).
 * delays = retards cumules annonces par tache ; restoreAt = instant de restauration annonce d'une ressource en panne.
 */
public record StateView(int time, int deadline, List<String> done, List<String> voided, List<Running> running,
                        Map<String, Integer> stock, Map<String, Integer> capacity, Map<String, Integer> usage,
                        List<String> goal, boolean overcommitted,
                        Map<String, Integer> delays, Map<String, Integer> restoreAt) {
    public record Running(String task, int mode, int remaining) {}

    public boolean isDone(String t) { return done.contains(t); }
    public boolean isVoid(String t) { return voided.contains(t); }
    public Running runningOf(String t) { for (Running r : running) if (r.task().equals(t)) return r; return null; }
}
