package fr.rcrn.cogloop.diag;

import fr.rcrn.cogloop.ctrl.Arm;
import fr.rcrn.cogloop.ctrl.CtrlNet;
import fr.rcrn.cogloop.ctrl.DataSets;
import fr.rcrn.cogloop.ctrl.Trainer;
import fr.rcrn.cogloop.env.Instance;
import fr.rcrn.cogloop.env.eval.EvalMain;

import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.zip.GZIPOutputStream;

/** Chargement des jeux (validation seulement) et des modeles entraines (lecture), sorties CSV. */
public final class DiagIO {
    private DiagIO() {}
    public static final Path OUT = Paths.get("experiments/cogloop/diag/results");

    public static Map<String, List<Instance>> sets() { return EvalMain.buildSets(DataSets.TEST_N, DataSets.SLACK); }

    /** Modele entraine (version "2" = MVP 2, "2b" = MVP 2b) -> DiagNet FAITHFUL. */
    public static DiagNet model(String version, Arm arm, int seed) throws IOException {
        Trainer.Config cfg = version.equals("2b") ? Trainer.Config.v2b() : new Trainer.Config();
        CtrlNet c = Trainer.newNet(arm, seed, cfg);
        Trainer.load(c, Paths.get("experiments/cogloop/ctrl/" + (version.equals("2b") ? "models_2b" : "models") + "/" + arm + "_s" + seed + ".bin").toFile());
        return DiagNet.fromCtrl(c);
    }

    public static PrintWriter gz(Path p) throws IOException {
        Files.createDirectories(p.getParent());
        return new PrintWriter(new OutputStreamWriter(new GZIPOutputStream(new FileOutputStream(p.toFile())), "UTF-8"));
    }
    public static PrintWriter txt(Path p) throws IOException { Files.createDirectories(p.getParent()); return new PrintWriter(Files.newBufferedWriter(p)); }
}
