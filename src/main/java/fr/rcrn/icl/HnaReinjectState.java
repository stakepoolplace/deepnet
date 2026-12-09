package fr.rcrn.icl;

import fr.rcrn.neural.ad.AdamState;
import fr.rcrn.neural.ad.Param;
import fr.rcrn.neural.ad.ParamStore;

import java.io.*;
import java.nio.file.*;
import java.util.ArrayList;
import java.util.List;

/** Full deterministic state at a batch boundary. A run signature identifies its stateless sampling schedule. */
final class HnaReinjectState {
    private static final String MAGIC = "HNA-REINJECT-STATE/1";
    private record Entry(double[][] adam, double[] gradient) {}

    static void save(Path path, String signature, ParamStore store) throws IOException {
        Path tmp = Files.createTempFile(path.toAbsolutePath().getParent(), ".hna-", ".tmp");
        try {
            try (var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp)))) {
                out.writeUTF(MAGIC);
                out.writeUTF(signature);
                out.writeInt(HcmtCheckpoint.clock(store));
                out.writeInt(store.all().size());
                for (Param p : store.all()) {
                    out.writeUTF(p.name);
                    out.writeInt(p.r);
                    out.writeInt(p.c);
                    for (double[] a : AdamState.save(p)) for (double value : a) out.writeDouble(value);
                    for (double g : p.g) out.writeDouble(g);
                }
            }
            Files.move(tmp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    static int load(Path path, String signature, ParamStore store) throws IOException {
        List<Entry> entries = new ArrayList<>();
        int step;
        try (var in = new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (!MAGIC.equals(in.readUTF()) || !signature.equals(in.readUTF()))
                throw new IOException("Incompatible checkpoint version or run signature");
            step = in.readInt();
            if (step < 0 || in.readInt() != store.all().size()) throw new IOException("Invalid step or parameter count");
            for (Param p : store.all()) {
                if (!p.name.equals(in.readUTF()) || p.r != in.readInt() || p.c != in.readInt())
                    throw new IOException("Parameter layout differs for " + p.name);
                double[][] a = new double[3][p.v.length];
                for (double[] row : a) for (int j = 0; j < row.length; j++) row[j] = readFinite(in);
                double[] g = new double[p.v.length];
                for (int j = 0; j < g.length; j++) g[j] = readFinite(in);
                entries.add(new Entry(a, g));
            }
            if (in.read() != -1) throw new IOException("Trailing checkpoint bytes");
        }
        for (int i = 0; i < entries.size(); i++) {
            Param p = store.all().get(i);
            Entry e = entries.get(i);
            AdamState.restore(p, e.adam);
            System.arraycopy(e.gradient, 0, p.g, 0, p.g.length);
        }
        HcmtCheckpoint.clock(store, step);
        return step;
    }

    private static double readFinite(DataInputStream in) throws IOException {
        double value = in.readDouble();
        if (!Double.isFinite(value)) throw new IOException("Nonfinite checkpoint value");
        return value;
    }
}
