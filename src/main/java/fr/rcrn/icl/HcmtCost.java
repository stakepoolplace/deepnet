package fr.rcrn.icl;
import fr.rcrn.neural.ad.*; import java.util.*;
/** coût de calcul indépendant du nombre de paramètres : temps d'inférence par épisode et temps d'un pas d'entraînement (lot 16), mêmes épisodes, même machine. */
public class HcmtCost { public static void main(String[] a) { HcmtWorld w = new HcmtWorld(1); Random r = new Random(1); List<Hcmt.In> eps = new ArrayList<>(); for (int i = 0; i < 400; i++) eps.add(HcmtRun.toIn(w.gen(r, HcmtWorld.Split.VAL, HcmtWorld.COMP)));
  for (String spec : a) { String[] p = spec.split("@"); Hcmt m = HcmtRun.make(p[0], p[1], 1); if (m.cfg.emaTarget) m.initEma();
    for (int i = 0; i < 100; i++) m.predictAns(eps.get(i), null); long t = System.nanoTime(); for (int i = 0; i < 400; i++) m.predictAns(eps.get(i), null); double inf = (System.nanoTime() - t) / 400e6;
    Random q = new Random(2); for (int k = 0; k < 3; k++) m.step(eps.subList(16 * k, 16 * k + 16), q, 1e-4, null); t = System.nanoTime(); for (int k = 3; k < 13; k++) m.step(eps.subList(16 * k, 16 * k + 16), q, 1e-4, null); double tr = (System.nanoTime() - t) / 10e6;
    System.out.printf(Locale.ROOT, "COUT %s params=%d inference_ms_par_episode=%.2f pas_entrainement_ms=%.0f%n", spec, m.params(), inf, tr); } } }
