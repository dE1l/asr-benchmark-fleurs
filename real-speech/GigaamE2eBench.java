import ai.onnxruntime.*;
import org.json.JSONArray;
import org.json.JSONObject;

import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public class GigaamE2eBench {
    private static final int SAMPLE_RATE = 16000;
    private static final int PACKET_SAMPLES = 1600; // 100 ms

    private static long[] readProcMemKb() {
        long hwm = -1, rss = -1;
        try (BufferedReader br = new BufferedReader(new FileReader("/proc/self/status"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("VmHWM:")) hwm = parseFirstLong(line.substring(6));
                else if (line.startsWith("VmRSS:")) rss = parseFirstLong(line.substring(6));
            }
        } catch (IOException ignored) {}
        return new long[]{hwm, rss};
    }

    private static long parseFirstLong(String s) {
        return Long.parseLong(s.trim().split("\\s+")[0]);
    }

    private static String readText(File file) throws IOException {
        byte[] buf = new byte[(int) file.length()];
        try (DataInputStream dis = new DataInputStream(new FileInputStream(file))) {
            dis.readFully(buf);
        }
        return new String(buf, StandardCharsets.UTF_8);
    }

    private static float[] readWavMono16k(File file) throws IOException {
        byte[] bytes = new byte[(int) file.length()];
        try (DataInputStream dis = new DataInputStream(new FileInputStream(file))) {
            dis.readFully(bytes);
        }
        ByteBuffer bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        if (bytes.length < 12) throw new IOException("WAV too short: " + file);
        if (bb.get(0) != 'R' || bb.get(1) != 'I' || bb.get(2) != 'F' || bb.get(3) != 'F'
                || bb.get(8) != 'W' || bb.get(9) != 'A' || bb.get(10) != 'V' || bb.get(11) != 'E') {
            throw new IOException("Not RIFF/WAVE: " + file);
        }
        int audioFormat = -1, channels = -1, sampleRate = -1, bitsPerSample = -1;
        int dataOffset = -1, dataSize = -1;
        int pos = 12;
        while (pos + 8 <= bytes.length) {
            String id = new String(bytes, pos, 4, StandardCharsets.US_ASCII);
            int size = bb.getInt(pos + 4);
            int body = pos + 8;
            if (body + size > bytes.length) throw new IOException("Truncated chunk " + id + " in " + file);
            if (id.equals("fmt ")) {
                audioFormat = bb.getShort(body) & 0xFFFF;
                channels = bb.getShort(body + 2) & 0xFFFF;
                sampleRate = bb.getInt(body + 4);
                bitsPerSample = bb.getShort(body + 14) & 0xFFFF;
            } else if (id.equals("data")) {
                dataOffset = body;
                dataSize = size;
                break;
            }
            pos = body + size + (size & 1);
        }
        if (audioFormat != 1 || channels != 1 || sampleRate != SAMPLE_RATE || bitsPerSample != 16 || dataOffset < 0) {
            throw new IOException(String.format(Locale.US,
                "Unsupported WAV %s: fmt=%d ch=%d sr=%d bits=%d dataOffset=%d",
                file, audioFormat, channels, sampleRate, bitsPerSample, dataOffset));
        }
        int samples = dataSize / 2;
        float[] pcm = new float[samples];
        for (int i = 0; i < samples; i++) {
            pcm[i] = bb.getShort(dataOffset + i * 2) / 32768.0f;
        }
        return pcm;
    }

    private interface WindowDecoder {
        void decode(float[] pcm, int validFrames) throws OrtException;
    }

    private static final class AudioPackets {
        private final int fft;
        private final int hop;
        private final int frames;
        private final WindowDecoder decoder;
        private final float[] buffer;
        private int filled = 0;
        private boolean finished = false;
        private int windowStart = 0;
        int decodedSamples = 0;

        AudioPackets(int fft, int hop, int frames, WindowDecoder decoder) {
            this.fft = fft;
            this.hop = hop;
            this.frames = frames;
            this.decoder = decoder;
            this.buffer = new float[fft + (frames - 1) * hop];
        }

        void accept(float[] pcm) throws OrtException {
            if (finished) throw new IllegalStateException("finished");
            int offset = 0;
            while (offset < pcm.length) {
                int count = Math.min(pcm.length - offset, buffer.length - filled);
                System.arraycopy(pcm, offset, buffer, filled, count);
                offset += count;
                filled += count;
                if (filled == buffer.length) {
                    decodeWindow(frames);
                    int advance = frames * hop;
                    System.arraycopy(buffer, advance, buffer, 0, buffer.length - advance);
                    filled -= advance;
                    windowStart += advance;
                }
            }
        }

        void flush() throws OrtException {
            if (finished) return;
            finished = true;
            if (filled >= fft) {
                int validFrames = 1 + (filled - fft) / hop;
                Arrays.fill(buffer, filled, buffer.length, 0f);
                decodeWindow(validFrames);
            }
        }

        private void decodeWindow(int validFrames) throws OrtException {
            decoder.decode(buffer, validFrames);
            decodedSamples = windowStart + fft + (validFrames - 1) * hop;
        }
    }

    private static final class GigaamEngine implements Closeable {
        final OrtEnvironment env;
        final String prefix;
        final int fft, hop, frames, maxSymbols, languageSlots;
        final List<String> pieces = new ArrayList<>();
        final List<String> languages = new ArrayList<>();
        final List<OrtSession> sessions = new ArrayList<>();
        final Map<OrtSession, Map<String, TensorInfo>> stateInputs = new IdentityHashMap<>();
        final OrtSession mel, frontend, encoder, predictor, joint;
        final double smallInitS, encoderInitS, metaInitS, sessionInitS;

        GigaamEngine(OrtEnvironment env, File dir, String encoderFile, String flagsCsv) throws Exception {
            this.env = env;
            JSONObject config = new JSONObject(readText(new File(dir, "android.json")));
            this.prefix = config.getString("prefix");
            this.fft = config.getInt("fft");
            this.hop = config.getInt("hop");
            this.frames = config.getInt("frames");
            this.maxSymbols = config.getInt("max_symbols");
            this.languageSlots = config.getInt("language_slots");
            JSONArray pArr = config.getJSONArray("pieces");
            for (int i = 0; i < pArr.length(); i++) pieces.add(pArr.getString(i));
            JSONArray lArr = config.getJSONArray("languages");
            for (int i = 0; i < lArr.length(); i++) languages.add(lArr.getString(i));

            long tAll = System.nanoTime();
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                opts.addConfigEntry("session.intra_op.allow_spinning", "0");
                opts.setIntraOpNumThreads(1);
                opts.setInterOpNumThreads(1);
                mel = open(new File(dir, "mel.onnx"), opts);
                frontend = open(new File(dir, prefix + "_stream_frontend.onnx"), opts);
                predictor = open(new File(dir, prefix + "_e2e_decoder.onnx"), opts);
                joint = open(new File(dir, prefix + "_e2e_joint.onnx"), opts);
                long tEnc = System.nanoTime();
                smallInitS = (tEnc - tAll) / 1e9;

                opts.setIntraOpNumThreads(4);
                for (String tok : flagsCsv.split(",")) {
                    String f = tok.trim();
                    if (f.isEmpty() || f.equals("seq")) {
                        opts.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.SEQUENTIAL);
                        opts.setInterOpNumThreads(1);
                    } else if (f.equals("par2")) {
                        opts.setExecutionMode(OrtSession.SessionOptions.ExecutionMode.PARALLEL);
                        opts.setInterOpNumThreads(2);
                    } else if (f.equals("noopt")) {
                        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT);
                    } else if (f.equals("sym4")) {
                        opts.setSymbolicDimensionValue("frames", 4);
                    } else if (f.equals("info")) {
                        opts.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_INFO);
                    } else if (f.startsWith("saveonnx:")) {
                        opts.setOptimizedModelFilePath(f.substring("saveonnx:".length()));
                    } else {
                        throw new IllegalArgumentException("Unknown flag: " + f);
                    }
                }
                encoder = open(new File(dir, encoderFile), opts);
                long tMeta = System.nanoTime();
                encoderInitS = (tMeta - tEnc) / 1e9;

                for (OrtSession s : Arrays.asList(frontend, encoder, predictor)) {
                    Map<String, TensorInfo> m = new LinkedHashMap<>();
                    for (Map.Entry<String, NodeInfo> e : s.getInputInfo().entrySet()) {
                        m.put(e.getKey(), (TensorInfo) e.getValue().getInfo());
                    }
                    stateInputs.put(s, m);
                }
                long tDone = System.nanoTime();
                metaInitS = (tDone - tMeta) / 1e9;
                sessionInitS = (tDone - tAll) / 1e9;
            } catch (Throwable err) {
                close();
                throw err;
            }
        }

        private OrtSession open(File path, OrtSession.SessionOptions opts) throws OrtException {
            OrtSession s = env.createSession(path.getPath(), opts);
            sessions.add(s);
            return s;
        }

        Stream openStream(String lang) throws OrtException {
            int idx = languages.indexOf(lang);
            if (idx < 0 && !lang.equals("auto")) throw new IllegalArgumentException("Unsupported lang: " + lang);
            float[] vec = new float[languageSlots];
            vec[idx + 1] = 1.0f;
            return new Stream(vec);
        }

        OrtSession.Result runWithState(OrtSession session, Map<String, OnnxTensor> inputs, OrtSession.Result state,
                                       boolean isPredictor) throws OrtException {
            Map<String, OnnxTensor> supplied = new LinkedHashMap<>();
            List<OnnxTensor> temps = new ArrayList<>();
            try {
                Map<String, TensorInfo> expected = stateInputs.get(session);
                for (Map.Entry<String, TensorInfo> e : expected.entrySet()) {
                    String key = e.getKey();
                    OnnxTensor t = inputs.get(key);
                    if (t == null && state != null) {
                        String outName = isPredictor ? (key.equals("hi") ? "ho" : "co") : ("next_" + key);
                        t = (OnnxTensor) state.get(outName).orElseThrow();
                    }
                    if (t == null) {
                        t = zeroTensor(e.getValue());
                        temps.add(t);
                    }
                    supplied.put(key, t);
                }
                return session.run(supplied);
            } finally {
                for (OnnxTensor t : temps) t.close();
            }
        }

        private OnnxTensor zeroTensor(TensorInfo info) throws OrtException {
            long[] raw = info.getShape();
            long[] shape = new long[raw.length];
            long n = info.type.size;
            for (int i = 0; i < raw.length; i++) {
                shape[i] = raw[i] < 0 ? 1L : raw[i];
                n = Math.multiplyExact(n, shape[i]);
            }
            ByteBuffer buf = ByteBuffer.allocateDirect(Math.toIntExact(n)).order(ByteOrder.nativeOrder());
            return OnnxTensor.createTensor(env, buf, shape, info.type);
        }

        OnnxTensor longs(long val, long... shape) throws OrtException {
            return OnnxTensor.createTensor(env, LongBuffer.wrap(new long[]{val}), shape);
        }

        OnnxTensor floats(float[] vals, long... shape) throws OrtException {
            return OnnxTensor.createTensor(env, FloatBuffer.wrap(vals), shape);
        }

        @Override
        public void close() {
            for (int i = sessions.size() - 1; i >= 0; i--) {
                try { sessions.get(i).close(); } catch (Exception ignored) {}
            }
            sessions.clear();
        }

        final class Stream implements Closeable {
            private final OnnxTensor language;
            private final StringBuilder text = new StringBuilder();
            private OrtSession.Result frontState = null;
            private OrtSession.Result encoderState = null;
            private OrtSession.Result prediction = null;
            private final AudioPackets packets;
            double computeSec = 0.0;
            double maxBlockSec = 0.0;
            double firstTextSec = -1.0;
            double firstAudioSec = -1.0;
            long wallStartNs = 0L;
            int acceptedSamples = 0;

            Stream(float[] langVec) throws OrtException {
                this.language = floats(langVec, 1, langVec.length);
                this.packets = new AudioPackets(fft, hop, frames, this::decodeWindow);
            }

            void accept(float[] chunk) throws OrtException {
                acceptedSamples += chunk.length;
                packets.accept(chunk);
            }

            String flush() throws OrtException {
                packets.flush();
                return transcript();
            }

            String transcript() {
                String s = text.toString();
                int i = 0;
                while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++;
                return s.substring(i);
            }

            int decodedSamples() { return packets.decodedSamples; }

            private void decodeWindow(float[] samples, int validFrames) throws OrtException {
                long tb = System.nanoTime();
                try (OnnxTensor audio = floats(samples, 1, 1, samples.length);
                     OrtSession.Result melRes = mel.run(Collections.singletonMap("pcm", audio));
                     OnnxTensor len = longs(validFrames, 1)) {
                    Map<String, OnnxTensor> fIn = new HashMap<>();
                    fIn.put("features", (OnnxTensor) melRes.get("mel").orElseThrow());
                    fIn.put("feature_lengths", len);
                    OrtSession.Result nextFront = runWithState(frontend, fIn, frontState, false);
                    if (frontState != null) frontState.close();
                    frontState = nextFront;
                }
                Map<String, OnnxTensor> eIn = new HashMap<>();
                eIn.put("features", (OnnxTensor) frontState.get("pre_encoded").orElseThrow());
                eIn.put("feature_lengths", (OnnxTensor) frontState.get("encoded_lengths").orElseThrow());
                eIn.put("language_vector", language);
                OrtSession.Result nextEnc = runWithState(encoder, eIn, encoderState, false);
                if (encoderState != null) encoderState.close();
                encoderState = nextEnc;

                OnnxTensor encT = (OnnxTensor) encoderState.get("encoded").orElseThrow();
                long[] shape = encT.getInfo().getShape();
                int channels = (int) shape[1];
                int nFrames = (int) shape[2];
                FloatBuffer values = encT.getFloatBuffer().duplicate();
                int count = (int) ((OnnxTensor) encoderState.get("encoded_lengths").orElseThrow()).getLongBuffer().get(0);
                if (count < 0 || count > nFrames) {
                    throw new IllegalStateException("Bad encoded_lengths=" + count + " nFrames=" + nFrames);
                }
                float[] frame = new float[channels];
                for (int f = 0; f < count; f++) {
                    for (int c = 0; c < channels; c++) frame[c] = values.get(c * nFrames + f);
                    decodeFrame(frame);
                }
                double blockS = (System.nanoTime() - tb) / 1e9;
                computeSec += blockS;
                if (blockS > maxBlockSec) maxBlockSec = blockS;
                if (firstTextSec < 0 && transcript().length() > 0) {
                    firstTextSec = (System.nanoTime() - wallStartNs) / 1e9;
                    firstAudioSec = acceptedSamples / (double) SAMPLE_RATE;
                }
            }

            private void decodeFrame(float[] frame) throws OrtException {
                if (prediction == null) updatePrediction(pieces.size());
                try (OnnxTensor enc = floats(frame, 1, frame.length, 1)) {
                    for (int step = 0; step < maxSymbols; step++) {
                        FloatBuffer pOut = ((OnnxTensor) prediction.get("dec").orElseThrow()).getFloatBuffer().duplicate();
                        float[] vec = new float[pOut.remaining()];
                        pOut.get(vec);
                        int token;
                        try (OnnxTensor dec = floats(vec, 1, vec.length, 1)) {
                            Map<String, OnnxTensor> jIn = new HashMap<>();
                            jIn.put("enc", enc);
                            jIn.put("dec", dec);
                            try (OrtSession.Result jRes = joint.run(jIn)) {
                                FloatBuffer logits = ((OnnxTensor) jRes.get("joint").orElseThrow()).getFloatBuffer().duplicate();
                                int n = logits.remaining();
                                int bestIdx = 0;
                                float bestVal = logits.get(0);
                                for (int i = 1; i < n; i++) {
                                    float v = logits.get(i);
                                    if (v > bestVal) {
                                        bestVal = v;
                                        bestIdx = i;
                                    }
                                }
                                token = bestIdx;
                            }
                        }
                        if (token == pieces.size()) return;
                        text.append(pieces.get(token).replace('\u2581', ' '));
                        updatePrediction(token);
                    }
                }
            }

            private void updatePrediction(int token) throws OrtException {
                try (OnnxTensor lbl = longs(token, 1, 1)) {
                    OrtSession.Result next = runWithState(predictor, Collections.singletonMap("x", lbl), prediction, true);
                    if (prediction != null) prediction.close();
                    prediction = next;
                }
            }

            @Override
            public void close() {
                if (prediction != null) prediction.close();
                if (encoderState != null) encoderState.close();
                if (frontState != null) frontState.close();
                language.close();
            }
        }
    }

    private static void sleepUntilNs(long targetNs) throws InterruptedException {
        while (true) {
            long rem = targetNs - System.nanoTime();
            if (rem <= 0) return;
            long ms = rem / 1_000_000L;
            int ns = (int) (rem % 1_000_000L);
            Thread.sleep(ms, ns);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 5) {
            System.err.println("Usage: GigaamE2eBench <modelDir> <encoderFile> <flagsCsv> <paced|fast|saveonly> <wavDir> [clipsCsv]");
            System.exit(2);
        }
        File modelDir = new File(args[0]);
        String encoderFile = args[1];
        String flagsCsv = args[2];
        String mode = args[3];
        File wavDir = new File(args[4]);

        String savePath = null;
        for (String tok : flagsCsv.split(",")) {
            String f = tok.trim();
            if (f.startsWith("saveonnx:")) savePath = f.substring("saveonnx:".length());
        }

        List<String> clips = new ArrayList<>();
        if (args.length > 5 && !args[5].trim().isEmpty()) {
            for (String c : args[5].split(",")) {
                String t = c.trim();
                if (!t.isEmpty()) clips.add(t);
            }
        } else if (mode.equals("paced")) {
            clips.addAll(Arrays.asList("ru_ru_9", "ru_ru_9", "ru_ru_1", "ru_ru_13"));
        } else if (mode.equals("fast")) {
            clips.add("ru_ru_0");
            for (int i = 0; i < 20; i++) clips.add("ru_ru_" + i);
        }

        long tEnv = System.nanoTime();
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        double envS = (System.nanoTime() - tEnv) / 1e9;

        try (GigaamEngine engine = new GigaamEngine(env, modelDir, encoderFile, flagsCsv)) {
            long[] memInit = readProcMemKb();
            JSONObject header = new JSONObject();
            header.put("header", true);
            header.put("mode", mode);
            header.put("encoder", encoderFile);
            header.put("flags", flagsCsv);
            header.put("env_s", envS);
            header.put("small_init_s", engine.smallInitS);
            header.put("encoder_init_s", engine.encoderInitS);
            header.put("meta_init_s", engine.metaInitS);
            header.put("session_init_s", engine.sessionInitS);
            header.put("vmhwm_init_kb", memInit[0]);
            header.put("vmrss_init_kb", memInit[1]);
            header.put("lang", "ru");
            if (savePath != null) {
                header.put("saved_onnx", savePath);
                header.put("saved_bytes", new File(savePath).length());
            }
            System.out.println(header.toString());
            System.out.flush();

            if (mode.equals("saveonly")) return;

            boolean paced = mode.equals("paced");
            for (int ci = 0; ci < clips.size(); ci++) {
                String clip = clips.get(ci);
                boolean warmup = (clips.size() > 1 && ci == 0);
                float[] pcm = readWavMono16k(new File(wavDir, clip + ".wav"));
                try (GigaamEngine.Stream stream = engine.openStream("ru")) {
                    long t0 = System.nanoTime();
                    stream.wallStartNs = t0;
                    int offset = 0;
                    while (offset < pcm.length) {
                        int end = Math.min(offset + PACKET_SAMPLES, pcm.length);
                        float[] chunk = Arrays.copyOfRange(pcm, offset, end);
                        if (paced) {
                            long targetNs = t0 + ((long) end * 1_000_000_000L) / SAMPLE_RATE;
                            sleepUntilNs(targetNs);
                        }
                        stream.accept(chunk);
                        offset = end;
                    }
                    String hyp = stream.flush();
                    double decodeSec = (System.nanoTime() - t0) / 1e9;
                    long[] mem = readProcMemKb();

                    JSONObject row = new JSONObject();
                    row.put("clip", clip);
                    row.put("warmup", warmup);
                    row.put("audio_sec", pcm.length / (double) SAMPLE_RATE);
                    row.put("decoded_samples", stream.decodedSamples());
                    row.put("decode_sec", decodeSec);
                    row.put("compute_sec", stream.computeSec);
                    row.put("max_block_s", stream.maxBlockSec);
                    row.put("first_text_s", stream.firstTextSec);
                    row.put("first_audio_s", stream.firstAudioSec);
                    row.put("vmhwm_kb", mem[0]);
                    row.put("vmrss_kb", mem[1]);
                    row.put("hyp", hyp);
                    row.put("lang", "ru");
                    System.out.println(row.toString());
                    System.out.flush();
                }
            }
        }
    }
}
