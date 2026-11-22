package fr.rcrn.cogloop.guide;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.ctrl.Trainer;
import fr.rcrn.cogloop.env.*;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

/** Chargement des modeles 2b FULL (lecture seule), des jeux (MVP 0, validation + TEST) et execution parallele (3 fils) d'episodes avec diagnostics. */
public final class GuideIO {
    private GuideIO() {}
    public static final Path OUT = Paths.get("experiments/cogloop/guide/results");

    public static CtrlNet model(int seed) throws IOException {
        CtrlNet c = Trainer.newNet(Arm.FULL, seed, Trainer.Config.v2b());
        Trainer.load(c, Paths.get("experiments/cogloop/ctrl/models_2b/FULL_s" + seed + ".bin").toFile());
        return c;
    }

    public record Row(String set, String agent, int model, String instance, int nNeeded, String family, String status, boolean success, int finish, int optimum, int deadline,
                      long evals, int rejected, int starts, int aborts, int waits, Map<String, Object> diag) {}

    /** Execute `factory` sur chaque instance (graine d'agent 1, paraphrases TRAIN, comme Evaluation.run), 3 fils. */
    public static List<Row> run(String set, List<Instance> inst, String label, int model, Function<Instance, Agent> factory) {
        ExecutorService ex = Executors.newFixedThreadPool(3);
        List<Future<Row>> fs = new ArrayList<>();
        for (Instance in : inst) fs.add(ex.submit(() -> {
            Agent ag = factory.apply(in);
            EpisodeResult x = Episode.run(in.scenario, in.id, ag, 1L, Renderer.Paraphrases.TRAIN, 7001L);
            return new Row(set, label, model, in.id, in.nNeeded, in.family.name(), x.status(), x.success(), x.finishTime(), in.optimum, x.deadline(), x.evaluations(), x.rejected(), x.startActions(), x.abortActions(), x.waits(), ag.diagnostics());
        }));
        List<Row> out = new ArrayList<>();
        try { for (var f : fs) out.add(f.get()); } catch (Exception e) { throw new RuntimeException(e); } finally { ex.shutdown(); }
        return out;
    }

    static final List<String> DIAG_KEYS = List.of("replans", "fallbackSteps", "planActions", "fallbackActions", "decisions", "passes", "cpuNetNs", "cpuSearchNs", "plansFound", "agreeNet", "agreeDen",
            "plansCompared", "plansDiffFirstTick", "plansDiffFinish", "plansBetter", "plansWorse", "overrides");
    public static String header() { return "jeu;agent;modele;instance;nNeeded;famille;statut;succes;fin;optimum;echeance;evals;rejets;starts;aborts;waits;" + String.join(";", DIAG_KEYS); }
    public static String csv(Row r) {
        StringBuilder sb = new StringBuilder();
        sb.append(String.join(";", r.set, r.agent, "" + r.model, r.instance, "" + r.nNeeded, r.family, r.status, r.success ? "1" : "0", "" + r.finish, "" + r.optimum, "" + r.deadline, "" + r.evals, "" + r.rejected, "" + r.starts, "" + r.aborts, "" + r.waits));
        for (String k : DIAG_KEYS) sb.append(';').append(r.diag.containsKey(k) ? String.valueOf(r.diag.get(k)) : "");
        return sb.toString();
    }
}
