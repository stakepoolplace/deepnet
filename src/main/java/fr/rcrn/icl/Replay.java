package fr.rcrn.icl;

import java.util.*;

/**
 * V21 — Rejeu des expériences, composant générique (indépendant d'EWC, combinable avec lui). Tampon par tâche, capacité fixe, politique de remplissage (tirage uniforme sans remise parmi les candidats ou « étroit » = restreint à un sous-ensemble de clés),
 * échantillonnage uniforme sur l'ensemble du tampon ; statistiques de coût (nombre d'expériences stockées, nombre de relectures) et de diversité (expériences distinctes, cellules distinctes).
 */
public final class Replay {
    private final Map<String, List<RelComp2.Ex>> store = new LinkedHashMap<>(); private final Set<String> distinct = new HashSet<>(); public long replayed = 0; public final int perTask;
    public Replay(int perTask) { this.perTask = perTask; }
    /** Enregistre jusqu'à perTask expériences de la tâche (les premières de la liste fournie ; la liste est déjà tirée au hasard par l'appelant). */
    public void addTask(String task, List<RelComp2.Ex> candidates) { List<RelComp2.Ex> l = new ArrayList<>(candidates.subList(0, Math.min(perTask, candidates.size()))); store.put(task, l); for (RelComp2.Ex e : l) distinct.add(Arrays.toString(e.tok)); }
    public boolean isEmpty() { return store.isEmpty() || size() == 0; }
    public int size() { int n = 0; for (List<RelComp2.Ex> l : store.values()) n += l.size(); return n; }
    public int distinctCount() { return distinct.size(); }
    public int tasks() { return store.size(); }
    public long storedDoubles() { long n = 0; for (List<RelComp2.Ex> l : store.values()) for (RelComp2.Ex e : l) n += e.tok.length + 1; return n; }
    public RelComp2.Ex sample(Random r) { int k = r.nextInt(size()); for (List<RelComp2.Ex> l : store.values()) { if (k < l.size()) { replayed++; return l.get(k); } k -= l.size(); } throw new IllegalStateException(); }
    /** Nombre de cellules (relation, opération) distinctes couvertes par le tampon (décodage du jeton REL/OP). */
    public int cellsCovered() { Set<Integer> s = new HashSet<>(); for (List<RelComp2.Ex> l : store.values()) for (RelComp2.Ex e : l) { RelComp.Inst q = RelComp.dec(e.tok, 0); s.add(q.rel * 3 + q.op); } return s.size(); }
    public String stats() { return String.format("tampon: tâches=%d expériences=%d distinctes=%d cellules=%d relectures=%d", tasks(), size(), distinctCount(), cellsCovered(), replayed); }
}
