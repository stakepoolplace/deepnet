package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.env.*;

import java.util.*;

/** Ajoute k taches DECONNECTEES (sans prerequis, sans successeur, un mode de duree 1, demande nulle, ni consommation ni production) : le probleme utile est inchange. */
public final class Distract {
    private Distract() {}

    public static Scenario add(Scenario sc, int k) {
        if (k == 0) return sc;
        Statement s = sc.statement;
        int nr = s.resources().size(), ns = s.stocks().size();
        List<TaskSpec> tasks = new ArrayList<>(s.tasks());
        for (int i = 0; i < k; i++) tasks.add(new TaskSpec("zz_dist" + i, List.of(), List.of(new Mode(1, new int[nr])), new int[ns], new int[ns]));
        Statement s2 = new Statement(s.resources(), s.stocks(), tasks, s.goal(), s.deadline());
        return new Scenario(s2, sc.script);
    }
}
