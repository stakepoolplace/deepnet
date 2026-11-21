package fr.rcrn.cogloop.memory;

import java.util.List;
import java.util.Random;

/** Politique d'eviction d'une memoire PLEINE : renvoie l'indice de l'entree a remplacer par le nouvel episode, ou -1 pour rejeter le nouveau. */
public interface RetentionPolicy {
    String name();
    int victim(List<EpisodicMemory.Entry> entries, double newScore, long seen, Random rng);

    /** Remplace la plus faible saillance si le nouveau la depasse strictement (egalite : on garde l'ancien). */
    final class TopScore implements RetentionPolicy {
        public String name() { return "TOP_SCORE"; }
        public int victim(List<EpisodicMemory.Entry> es, double s, long seen, Random rng) {
            int w = 0;
            for (int i = 1; i < es.size(); i++) if (es.get(i).score() < es.get(w).score()) w = i;
            return s > es.get(w).score() ? w : -1;
        }
    }
    /** Remplace toujours le plus ancien. */
    final class Fifo implements RetentionPolicy {
        public String name() { return "FIFO"; }
        public int victim(List<EpisodicMemory.Entry> es, double s, long seen, Random rng) {
            int w = 0;
            for (int i = 1; i < es.size(); i++) if (es.get(i).writeTime() < es.get(w).writeTime()) w = i;
            return w;
        }
    }
    /** Echantillonnage par reservoir : chaque episode vu a la meme probabilite K/seen d'etre retenu (selection uniforme). */
    final class Reservoir implements RetentionPolicy {
        public String name() { return "RESERVOIR"; }
        public int victim(List<EpisodicMemory.Entry> es, double s, long seen, Random rng) {
            long j = (long) (rng.nextDouble() * seen);
            return j < es.size() ? (int) j : -1;
        }
    }
}
