package fr.rcrn.cogloop.env.eval;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.regex.*;

/** Agrege results/llm_episodes_*.jsonl en results/llm_summary.csv (succes + Wilson, couts, erreurs de format, rejets, strates). */
public final class LlmSummary {
    public static void main(String[] a) throws IOException {
        ObjectMapper m = new ObjectMapper();
        StringBuilder sb = new StringBuilder("fichier;groupe;n;succes;taux;wilson_lo;wilson_hi;statuts;appels_moy;jetons_prompt_moy;jetons_sortie_moy;secondes_moy;erreurs_format_total;rejets_moy;"
            + "episodes_avec_rejet;STUCK;taux_interr;n_interr;taux_but;n_but;taux_plain;n_plain;motifs_rejets;verif_incoherents\n");
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(EvalMain.OUT, "llm_episodes_*.jsonl")) {
            List<Path> files = new ArrayList<>(); ds.forEach(files::add); Collections.sort(files);
            for (Path f : files) {
                List<JsonNode> all = new ArrayList<>();
                int limit = f.getFileName().toString().contains("_VAL_ID_") ? 30 : f.getFileName().toString().contains("_VAL_CAL_") ? 20 : 40; // effectifs de l'amendement 2
                for (String l : Files.readAllLines(f)) { if (all.size() < limit) all.add(m.readTree(l)); }
                Map<String, List<JsonNode>> groups = new LinkedHashMap<>(); groups.put("ALL", all);
                if (f.getFileName().toString().contains("_TEST_")) {
                    groups.put("TAILLE", all.stream().filter(n -> !nov(n)).toList()); groups.put("FORME", all.stream().filter(LlmSummary::nov).toList());
                }
                for (var g : groups.entrySet()) {
                    List<JsonNode> l = g.getValue(); int n = l.size(); if (n == 0) continue;
                    int k = 0, ep = 0, stuck = 0, ni = 0, ki = 0, ng = 0, kg = 0, np = 0, kp = 0, bad = 0; double calls = 0, pt = 0, et = 0, sec = 0, rej = 0, fmt = 0;
                    Map<String, Integer> st = new TreeMap<>(), reasons = new TreeMap<>();
                    for (JsonNode x : l) {
                        boolean s = x.get("success").asBoolean(); if (s) k++;
                        calls += x.get("calls").asDouble(); pt += x.get("promptTokens").asDouble(); et += x.get("evalTokens").asDouble(); sec += x.get("seconds").asDouble();
                        rej += x.get("rejected").asDouble(); fmt += x.get("parseErrors").asDouble(); if (x.get("rejected").asInt() > 0) ep++;
                        st.merge(x.get("status").asText(), 1, Integer::sum); if (x.get("status").asText().equals("STUCK")) stuck++;
                        boolean i = x.get("interruption").asBoolean(), c = x.get("goalChange").asBoolean();
                        if (i) { ni++; if (s) ki++; } if (c) { ng++; if (s) kg++; } if (!i && !c) { np++; if (s) kp++; }
                        if (!x.get("verifierConsistent").asBoolean()) bad++;
                        Matcher mm = Pattern.compile("([A-Z_]+)=(\\d+)").matcher(x.get("rejectReasons").asText());
                        while (mm.find()) reasons.merge(mm.group(1), Integer.parseInt(mm.group(2)), Integer::sum);
                    }
                    double[] w = Stats.wilson(k, n);
                    sb.append(String.format(Locale.ROOT, "%s;%s;%d;%d;%.4f;%.4f;%.4f;%s;%.1f;%.0f;%.0f;%.1f;%.0f;%.2f;%d;%d;%.4f;%d;%.4f;%d;%.4f;%d;%s;%d%n", f.getFileName(), g.getKey(), n, k, (double) k / n,
                        w[0], w[1], st.toString().replace(';', ','), calls / n, pt / n, et / n, sec / n, fmt, rej / n, ep, stuck, ni == 0 ? Double.NaN : (double) ki / ni, ni,
                        ng == 0 ? Double.NaN : (double) kg / ng, ng, np == 0 ? Double.NaN : (double) kp / np, np, reasons.toString().replace(';', ','), bad));
                }
            }
        }
        Files.writeString(EvalMain.OUT.resolve("llm_summary.csv"), sb.toString());
        System.out.println(sb);
    }
    static boolean nov(JsonNode n) { String f = n.get("family").asText(); return f.equals("LATTICE") || f.equals("SKIP"); }
}
