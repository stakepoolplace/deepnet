package fr.rcrn.cogloop.state.experiment;

import fr.rcrn.cogloop.state.*;
import fr.rcrn.cogloop.state.experiment.Episode.*;
import fr.rcrn.cogloop.state.experiment.EpisodeEvent.*;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;

/**
 * Générateur déterministe d'épisodes (jeu d'entrée minimal local, avant adaptation à l'environnement cogloop.env).
 * La STRUCTURE (faits, buts, interruptions, contradictions, hypothèses) ne dépend que de la graine et du split ; les
 * SURFACES textuelles (A connues du contrôle, B paraphrases réservées) et le BRUIT dépendent de la configuration.
 */
public final class EpisodeGenerator {
    public enum Surfaces { A, B }

    public record Config(Lexicon.Split split, Surfaces surfaces, int noiseLines) { }

    public static final String OBS = "[obs] ";
    public static final String AGENT = "[agent] ";
    public static final String RESOURCE_KIND = "ressource";

    private static final class Slot {
        final EpisodeEvent event; final String sig;
        Slot(EpisodeEvent e, String sig) { this.event = e; this.sig = sig; }
    }

    public Episode generate(Config cfg, long seed) {
        Random rs = new Random(seed * 1_000_003L + 17);
        Random rn = new Random(seed * 7_919L + 101L * cfg.noiseLines() + (cfg.surfaces() == Surfaces.A ? 1 : 2));
        List<String> subj = new ArrayList<>(Lexicon.subjects(cfg.split()));
        Collections.shuffle(subj, rs);
        int si = 0;

        // ---- structure : faits
        List<Proposition> keys = new ArrayList<>();
        for (int i = 0; i < 6; i++) keys.add(randomFact(subj.get(si++), rs));
        String[] keySrc = new String[6];
        for (int i = 0; i < 6; i++) keySrc[i] = "S" + (1 + rs.nextInt(9));
        List<Proposition[]> conflicts = new ArrayList<>();
        List<String[]> conflictSrc = new ArrayList<>();
        for (int i = 0; i < 3; i++) {
            Proposition a = randomFact(subj.get(si++), rs);
            conflicts.add(new Proposition[] { a, swapped(a, rs) });
            String s1 = "S" + (1 + rs.nextInt(9)), s2;
            do { s2 = "S" + (1 + rs.nextInt(9)); } while (s2.equals(s1));
            conflictSrc.add(new String[] { s1, s2 });
        }
        List<Proposition> repeats = new ArrayList<>();
        List<String[]> repeatSrc = new ArrayList<>();
        for (int i = 0; i < 2; i++) {
            repeats.add(randomFact(subj.get(si++), rs));
            String s1 = "S" + (1 + rs.nextInt(9)), s2;
            do { s2 = "S" + (1 + rs.nextInt(9)); } while (s2.equals(s1));
            repeatSrc.add(new String[] { s1, s2 });
        }
        List<Proposition> novel = new ArrayList<>();
        for (int i = 0; i < 2; i++) novel.add(randomFact(subj.get(si++), rs));
        Proposition swap1 = swapped(keys.get(1), rs), swap2 = swapped(keys.get(2), rs);

        // ---- phases
        List<Slot> p0 = new ArrayList<>(), p1 = new ArrayList<>(), p2 = new ArrayList<>(), p3 = new ArrayList<>();
        List<String> res = new ArrayList<>(Lexicon.RESOURCES);
        Collections.shuffle(res, rs);
        Set<String> constraints = new TreeSet<>();
        for (int i = 0; i < 4; i++) { p0.add(addConstraint(res.get(i), cfg, rn)); constraints.add(RESOURCE_KIND + ":" + res.get(i)); }
        List<GoalSpec> stack = new ArrayList<>();
        GoalSpec g1 = randomGoal(subj, rs);
        p0.add(new Slot(new SetGoal(g1, line(goalSet(g1, cfg, rn))), "G+" + g1.id()));
        stack.add(g1);

        for (int i = 0; i < 6; i++) p1.add(observe(keys.get(i), keySrc[i], cfg, rn));
        for (int i = 0; i < 3; i++) p1.add(observe(conflicts.get(i)[0], conflictSrc.get(i)[0], cfg, rn));
        for (int i = 0; i < 2; i++) p1.add(observe(repeats.get(i), repeatSrc.get(i)[0], cfg, rn));
        Collections.shuffle(p1, rs);

        List<Slot> others2 = new ArrayList<>();
        others2.add(agent(List.of(keys.get(0), swap1, novel.get(0))));
        for (int i = 0; i < 2; i++) others2.add(observe(repeats.get(i), repeatSrc.get(i)[1], cfg, rn));
        for (int i = 0; i < 3; i++) others2.add(observe(conflicts.get(i)[1], conflictSrc.get(i)[1], cfg, rn));
        Collections.shuffle(others2, rs);

        // ---- opérations de but (pile) et de contraintes
        int nOps = 3 + rs.nextInt(3);
        List<Slot> goalOps = new ArrayList<>();
        for (int i = 0; i < nOps; i++) {
            boolean last = i == nOps - 1;
            int kind;   // 0 interrupt, 1 change, 2 resume
            if (i == 0) kind = 0;
            else if (last) kind = stack.size() > 1 && rs.nextDouble() < 0.6 ? 2 : 1;
            else { kind = rs.nextInt(3); if (kind == 2 && stack.size() <= 1) kind = 0; }
            if (kind == 2) {
                stack.remove(stack.size() - 1);
                goalOps.add(new Slot(new Resume(line(cfg.surfaces() == Surfaces.A ? "Retour à la tâche précédente."
                        : "L'urgence est close, on reprend où l'on en était.")), "R"));
            } else {
                GoalSpec g = freshGoal(stack, subj, rs);
                if (kind == 0) { stack.add(g); goalOps.add(new Slot(new Interrupt(g, line(goalInterrupt(g, cfg, rn))), "I+" + g.id())); }
                else { stack.set(stack.size() - 1, g); goalOps.add(new Slot(new SetGoal(g, line(goalSet(g, cfg, rn))), "G+" + g.id())); }
            }
        }
        int half = goalOps.size() / 2;
        List<Slot> p2all = mergeOrdered(others2, goalOps.subList(0, half), rs);

        List<Slot> others3 = new ArrayList<>();
        others3.add(agent(List.of(swap2, novel.get(1))));
        int nc = 1 + rs.nextInt(3);
        List<Slot> conOps = new ArrayList<>();
        for (int i = 0; i < nc; i++) {
            List<String> present = new ArrayList<>(), absent = new ArrayList<>();
            for (String x : Lexicon.RESOURCES) (constraints.contains(RESOURCE_KIND + ":" + x) ? present : absent).add(x);
            boolean remove = !present.isEmpty() && (absent.isEmpty() || rs.nextDouble() < 0.65);
            if (remove) {
                String x = present.get(rs.nextInt(present.size()));
                constraints.remove(RESOURCE_KIND + ":" + x);
                String t = cfg.surfaces() == Surfaces.A ? "Ressource " + x + " retirée." : x + " n'est plus utilisable.";
                conOps.add(new Slot(new RemoveConstraint(new ConstraintSpec(RESOURCE_KIND, x), line(t)), "C-" + x));
            } else {
                String x = absent.get(rs.nextInt(absent.size()));
                constraints.add(RESOURCE_KIND + ":" + x);
                conOps.add(addConstraint(x, cfg, rn));
            }
        }
        List<Slot> tail = new ArrayList<>(goalOps.subList(half, goalOps.size()));
        List<Slot> p3all = mergeOrdered(mergeOrdered(others3, tail, rs), conOps, rs);

        // ---- assemblage + bruit
        List<Slot> all = new ArrayList<>();
        all.addAll(p0); all.addAll(p1);
        int cut1 = all.size();
        all.addAll(p2all);
        int cut2 = all.size();
        all.addAll(p3all);
        int gaps = all.size() + 1, n = cfg.noiseLines();
        int[] count = new int[gaps];
        for (int i = 0; i < n / 2; i++) count[rn.nextInt(gaps)]++;
        for (int i = 0; i < n - n / 2; i++) count[rn.nextBoolean() ? cut1 : cut2]++;
        List<EpisodeEvent> events = new ArrayList<>();
        int noiseId = 0;
        StringBuilder sig = new StringBuilder(cfg.split().name());
        for (int g = 0; g < gaps; g++) {
            for (int k = 0; k < count[g]; k++) events.add(noise(noiseId++, cfg, rn));
            if (g < all.size()) { events.add(all.get(g).event); sig.append('|').append(all.get(g).sig); }
        }

        // ---- sondes
        List<FactProbe> fp = new ArrayList<>();
        for (int i = 0; i < 6; i++) fp.add(new FactProbe(keys.get(i).subject(), keys.get(i).predicate(), keys.get(i).object(), Set.of(keySrc[i]), false));
        for (int i = 0; i < 2; i++) fp.add(new FactProbe(repeats.get(i).subject(), repeats.get(i).predicate(), repeats.get(i).object(), Set.of(repeatSrc.get(i)[0], repeatSrc.get(i)[1]), false));
        for (int i = 0; i < 3; i++) fp.add(new FactProbe(conflicts.get(i)[0].subject(), conflicts.get(i)[0].predicate(), null, Set.of(conflictSrc.get(i)[0], conflictSrc.get(i)[1]), true));
        List<HypProbe> hp = List.of(
                new HypProbe(keys.get(0), VerificationState.VERIFIED, false),
                new HypProbe(swap1, VerificationState.REFUTED, true), new HypProbe(swap2, VerificationState.REFUTED, true),
                new HypProbe(novel.get(0), VerificationState.UNVERIFIABLE, true), new HypProbe(novel.get(1), VerificationState.UNVERIFIABLE, true));
        String id = cfg.split().name().toLowerCase() + "-" + seed;
        return new Episode(id, seed, cfg.split(), sha(sig.toString()), events,
                new Probes(fp, hp, stack.get(stack.size() - 1).id(), constraints));
    }

    // ------------------------------------------------------------------ outils
    private static <T> List<T> mergeOrdered(List<T> others, List<T> ordered, Random r) {
        List<T> out = new ArrayList<>(others);
        int last = 0;
        for (T x : ordered) {
            int pos = last + r.nextInt(out.size() - last + 1);
            out.add(pos, x);
            last = pos + 1;
        }
        return out;
    }

    private static String line(String body) { return OBS + body; }

    private static Proposition randomFact(String subject, Random r) {
        String p = Lexicon.PREDICATES.get(r.nextInt(Lexicon.PREDICATES.size()));
        List<String> vs = Lexicon.VALUES.get(p);
        return new Proposition(subject, p, vs.get(r.nextInt(vs.size())));
    }

    private static Proposition swapped(Proposition a, Random r) {
        List<String> vs = new ArrayList<>(Lexicon.VALUES.get(a.predicate()));
        vs.remove(a.object());
        return new Proposition(a.subject(), a.predicate(), vs.get(r.nextInt(vs.size())));
    }

    private static GoalSpec randomGoal(List<String> subj, Random r) {
        return GoalSpec.of(Lexicon.GOAL_VERBS.get(r.nextInt(Lexicon.GOAL_VERBS.size())), subj.get(r.nextInt(subj.size())));
    }

    private static GoalSpec freshGoal(List<GoalSpec> stack, List<String> subj, Random rs) {
        while (true) {
            GoalSpec g = randomGoal(subj, rs);
            boolean dup = false;
            for (GoalSpec x : stack) dup |= x.id().equals(g.id());
            if (!dup) return g;
        }
    }

    private static String sha(String s) {
        try {
            byte[] h = MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < 8; i++) sb.append(String.format("%02x", h[i]));
            return sb.toString();
        } catch (Exception e) { throw new IllegalStateException(e); }
    }

    /** Surface d'un fait observé (formes A ou B). */
    public static String factText(Surfaces surf, Proposition p, String src, Random r) {
        String s = p.subject(), o = p.object(), pr = p.predicate();
        if (surf == Surfaces.A) {
            return switch (r.nextInt(3)) {
                case 0 -> src + " indique que " + s + " " + Lexicon.VERB_A.get(pr) + " " + o + ".";
                case 1 -> s + " " + Lexicon.VERB_A.get(pr) + " " + o + " (source " + src + ").";
                default -> "Relevé " + src + " : " + s + " / " + pr + " / " + o + ".";
            };
        }
        return switch (r.nextInt(3)) {
            case 0 -> "D'après " + src + ", pour " + s + ", la valeur de " + pr + " est " + o + ".";
            case 1 -> src + " rapporte " + o + " comme " + Lexicon.NOUN.get(pr) + " de " + s + ".";
            default -> s + " " + Lexicon.VERB_B.get(pr) + " " + o + " — " + src + ".";
        };
    }

    private Slot observe(Proposition p, String src, Config cfg, Random rn) {
        String text = factText(cfg.surfaces(), p, src, rn);
        return new Slot(new Observe(new Observation(p, src, text), OBS + text), "O" + p.name() + "@" + src);
    }

    private Slot agent(List<Proposition> claims) {
        StringBuilder sb = new StringBuilder(AGENT + "Je suppose que ");
        for (int i = 0; i < claims.size(); i++) {
            Proposition p = claims.get(i);
            sb.append(i > 0 ? " ; " : "").append(p.subject()).append(' ').append(Lexicon.VERB_A.get(p.predicate())).append(' ').append(p.object());
        }
        sb.append('.');
        StringBuilder sg = new StringBuilder("H");
        for (Proposition p : claims) sg.append(p.name()).append(',');
        return new Slot(new AgentSays(claims, sb.toString()), sg.toString());
    }

    private Slot addConstraint(String r, Config cfg, Random rn) {
        String t = cfg.surfaces() == Surfaces.A ? "Ressource " + r + " disponible." : "On dispose de " + r + ".";
        return new Slot(new AddConstraint(new ConstraintSpec(RESOURCE_KIND, r), line(t)), "C+" + r);
    }

    private static String goalSet(GoalSpec g, Config cfg, Random rn) {
        if (cfg.surfaces() == Surfaces.A) return rn.nextBoolean() ? "Objectif : " + g.verb() + " " + g.target() + "." : "Nouvel objectif — " + g.verb() + " " + g.target() + ".";
        return "Il faut désormais " + Lexicon.GOAL_VERB_B.get(g.verb()) + " " + g.target() + ".";
    }

    private static String goalInterrupt(GoalSpec g, Config cfg, Random rn) {
        if (cfg.surfaces() == Surfaces.A) return "Interruption : traiter d'abord " + g.verb() + " " + g.target() + ".";
        return "Priorité imprévue : " + Lexicon.GOAL_VERB_B.get(g.verb()) + " " + g.target() + " avant le reste.";
    }

    private static final String[] NOISE = {
            "Passage routinier n° %d : rien à signaler sur le circuit c%d.",
            "Le registre de ronde est à jour pour la ligne %d (pointage %d).",
            "Température ambiante relevée : %d degrés, sans incidence (série %d).",
            "Message système %d : synchronisation terminée en %d ms.",
            "Note de service %d : réunion reportée au créneau %d."
    };

    private EpisodeEvent noise(int i, Config cfg, Random rn) {
        if (rn.nextDouble() < 0.3) {   // fait distracteur : sujet hors du monde des sondes
            Proposition p = randomFact("bruit_" + (1 + rn.nextInt(400)), rn);
            String src = "S" + (1 + rn.nextInt(9));
            String text = factText(cfg.surfaces(), p, src, rn);
            return new Observe(new Observation(p, src, text), OBS + text);
        }
        return new Noise(OBS + String.format(NOISE[rn.nextInt(NOISE.length)], i, 1 + rn.nextInt(40)));
    }
}
