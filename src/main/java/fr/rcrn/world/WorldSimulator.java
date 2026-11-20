package fr.rcrn.world;

import java.util.*;

/** Simulateur déterministe (VALIDATEUR et oracle de planification, séparé du moteur neuronal). */
public final class WorldSimulator {
    private WorldSimulator() { }

    public static List<GroundAction> groundActions(Collection<String> entities) {
        List<GroundAction> out = new ArrayList<>();
        for (ActionSchema s : PlanningWorld.SCHEMAS.values()) ground(s, 0, new ArrayList<>(), entities, out);
        return out;
    }

    private static void ground(ActionSchema s, int i, List<String> cur, Collection<String> ents, List<GroundAction> out) {
        if (i == s.paramTypes.size()) {
            if (s.name.equals("ALLER") && cur.get(1).equals(cur.get(2))) return;
            out.add(new GroundAction(s.name, List.copyOf(cur)));
            return;
        }
        for (String e : ents) {
            if (!PlanningWorld.typeOf(e).equals(s.paramTypes.get(i))) continue;
            cur.add(e);
            ground(s, i + 1, cur, ents, out);
            cur.remove(cur.size() - 1);
        }
    }

    public static boolean applicable(WorldState st, GroundAction a) {
        ActionSchema s = PlanningWorld.SCHEMAS.get(a.schema());
        for (ActionSchema.Pattern p : s.preconditions) {
            boolean holds = st.holds(s.instantiate(p, a.args()));
            if (holds == p.negated()) return false;
        }
        return true;
    }

    public static WorldState apply(WorldState st, GroundAction a) {
        ActionSchema s = PlanningWorld.SCHEMAS.get(a.schema());
        Set<Fact> add = new LinkedHashSet<>(), del = new LinkedHashSet<>();
        for (ActionSchema.Pattern p : s.add) add.add(s.instantiate(p, a.args()));
        for (ActionSchema.Pattern p : s.del) del.add(s.instantiate(p, a.args()));
        return st.with(add, del);
    }

    public static boolean goalReached(WorldState st, List<Fact> goal) {
        for (Fact g : goal) if (!st.holds(g)) return false;
        return true;
    }

    /** Plus court plan (BFS) ou null s'il n'existe pas dans la limite de profondeur. */
    public static List<GroundAction> shortestPlan(WorldState start, List<Fact> goal, List<GroundAction> actions, int maxDepth) {
        if (goalReached(start, goal)) return new ArrayList<>();
        Map<WorldState, WorldState> parent = new HashMap<>();
        Map<WorldState, GroundAction> via = new HashMap<>();
        Map<WorldState, Integer> depth = new HashMap<>();
        Deque<WorldState> q = new ArrayDeque<>();
        q.add(start);
        depth.put(start, 0);
        int expanded = 0;
        while (!q.isEmpty() && expanded < 50_000) {
            WorldState cur = q.poll();
            expanded++;
            int d = depth.get(cur);
            if (d >= maxDepth) continue;
            for (GroundAction a : actions) {
                if (!applicable(cur, a)) continue;
                WorldState nx = apply(cur, a);
                if (depth.containsKey(nx)) continue;
                depth.put(nx, d + 1);
                parent.put(nx, cur);
                via.put(nx, a);
                if (goalReached(nx, goal)) {
                    LinkedList<GroundAction> plan = new LinkedList<>();
                    WorldState x = nx;
                    while (!x.equals(start)) { plan.addFirst(via.get(x)); x = parent.get(x); }
                    return plan;
                }
                q.add(nx);
            }
        }
        return null;
    }

    /** Toutes les actions applicables qui rapprochent d'une unité du but (premier pas d'un plan optimal). */
    public static List<GroundAction> optimalFirstActions(WorldState st, List<Fact> goal, List<GroundAction> actions, int maxDepth) {
        List<GroundAction> plan = shortestPlan(st, goal, actions, maxDepth);
        if (plan == null || plan.isEmpty()) return new ArrayList<>();
        int best = plan.size();
        List<GroundAction> out = new ArrayList<>();
        for (GroundAction a : actions) {
            if (!applicable(st, a)) continue;
            WorldState nx = apply(st, a);
            List<GroundAction> p = shortestPlan(nx, goal, actions, best - 1);
            if (p != null && p.size() == best - 1) out.add(a);
        }
        return out;
    }

    public static List<GroundAction> applicableActions(WorldState st, List<GroundAction> actions) {
        List<GroundAction> out = new ArrayList<>();
        for (GroundAction a : actions) if (applicable(st, a)) out.add(a);
        return out;
    }
}
