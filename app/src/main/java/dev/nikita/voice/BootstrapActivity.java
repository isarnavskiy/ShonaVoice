package dev.nikita.voice;

import android.app.Activity;
import android.content.ClipData;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;

public final class BootstrapActivity extends Activity {
    private enum Phase { IDLE, WORKING, DOWNLOADING, READY, FAILED }
    private static volatile Phase phase = Phase.IDLE;
    private static volatile int percent = -1;
    private static volatile String problem = "";
    private final Handler handler = new Handler(Looper.getMainLooper());
    private ProgressBar bar;
    private TextView heading, detail;
    private Button retry, skip;
    private boolean launched;
    private Uri sharedAudioUri;
    /** The user chose to open the app before the downloads finished. */
    private static volatile boolean skipped;
    /** The built-in models are in place; only downloads can be missing. */
    private static volatile boolean extracted;

    private static synchronized void prepare(Context app) {
        if (phase == Phase.WORKING || phase == Phase.READY || phase == Phase.DOWNLOADING) return;
        percent = -1;
        problem = "";
        phase = Phase.WORKING;
        new Thread(() -> {
            try (ZipFile apk = new ZipFile(app.getApplicationInfo().sourceDir)) {
                File files = app.getExternalFilesDir(null);
                if (files == null) throw new IOException("Хранилище телефона недоступно.");
                ZipEntry indexEntry = apk.getEntry(EmbeddedModelFiles.BASE + EmbeddedModelFiles.INDEX);
                if (indexEntry == null) throw new IOException("Не найден индекс моделей внутри приложения.");
                byte[] index = EmbeddedModelFiles.readSmall(apk.getInputStream(indexEntry));
                JSONObject json = new JSONObject(new String(index, StandardCharsets.UTF_8));
                if (json.getInt("version") != 1) throw new IOException("Неизвестная версия моделей.");
                JSONArray items = json.getJSONArray("files");
                List<EmbeddedModelFiles.Model> plan = new ArrayList<>();
                for (int i = 0; i < items.length(); i++) {
                    JSONObject m = items.getJSONObject(i);
                    plan.add(new EmbeddedModelFiles.Model(m.getString("path"), m.getLong("bytes"), m.getString("sha256")));
                }
                File models = new File(files, "models");
                // Earlier versions shipped NLLB 600M and MMS voices; free the space they took.
                EmbeddedModelFiles.removeOthers(models, plan);
                EmbeddedModelFiles.install(apk, index, plan, models,
                        new File(app.getFilesDir(), "verified-models.properties"), null,
                        (done, total) -> percent = (int) (100 * done / total));
                extracted = true;
                download(app);
            } catch (Exception e) {
                String msg = e.getLocalizedMessage();
                if (msg != null && msg.contains("ENOSPC")) msg = "На телефоне закончилось свободное место.";
                problem = msg == null ? "Не удалось прочитать или сохранить модели." : msg;
                phase = Phase.FAILED;
            }
        }, "ShonaVoice-Models").start();
    }

    /** Download NLLB 1.3B, GigaAM and the Piper voices once; the app then works without internet. */
    private static void download(Context app) {
        ModelDownloads store = ModelDownloads.get(app);
        if (store == null) throw new IllegalStateException("Хранилище телефона недоступно.");
        if (store.missing().isEmpty() || skipped) {
            phase = Phase.READY;
            return;
        }
        percent = -1;
        problem = "";
        phase = Phase.DOWNLOADING;
        store.downloadAll();
    }

    private static String gigabytes(long bytes) {
        return String.format(java.util.Locale.forLanguageTag("ru"), "%.2f", bytes / 1.0e9);
    }

    private int dp(int value) { return (int) (getResources().getDisplayMetrics().density * value + 0.5f); }

    @SuppressWarnings("deprecation")
    private static Uri extractSharedAudio(Intent incoming) {
        if (incoming == null) return null;
        String action = incoming.getAction();
        if (Intent.ACTION_SEND.equals(action)) {
            Uri stream = incoming.getParcelableExtra(Intent.EXTRA_STREAM);
            if (stream != null) return stream;
            ClipData clip = incoming.getClipData();
            if (clip != null && clip.getItemCount() > 0) return clip.getItemAt(0).getUri();
        } else if (Intent.ACTION_VIEW.equals(action)) {
            return incoming.getData();
        }
        return null;
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        sharedAudioUri = extractSharedAudio(getIntent());
        if (sharedAudioUri == null && !isTaskRoot() && Intent.ACTION_MAIN.equals(getIntent().getAction()) &&
                getIntent().hasCategory(Intent.CATEGORY_LAUNCHER)) {
            finish();
            return;
        }
        int paper = Color.rgb(251, 247, 239);
        getWindow().setStatusBarColor(paper);
        getWindow().setNavigationBarColor(paper);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout body = new LinearLayout(this);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setGravity(Gravity.CENTER_VERTICAL);
        body.setPadding(dp(28), dp(20), dp(28), dp(20));
        body.setBackgroundColor(paper);
        heading = new TextView(this);
        heading.setTypeface(Typeface.SERIF);
        heading.setTextColor(Color.rgb(45, 43, 36));
        heading.setTextSize(31);
        heading.setText("Подготовка переводчика");
        body.addView(heading);
        detail = new TextView(this);
        detail.setTextSize(16);
        detail.setTextColor(Color.rgb(66, 60, 51));
        detail.setPadding(0, dp(12), 0, dp(20));
        body.addView(detail);
        bar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        bar.setMax(100);
        body.addView(bar, new LinearLayout.LayoutParams(-1, dp(8)));
        retry = new Button(this);
        retry.setText("Повторить");
        retry.setVisibility(View.GONE);
        retry.setOnClickListener(v -> {
            prepare(getApplicationContext());
            refresh.run();
        });
        body.addView(retry, new LinearLayout.LayoutParams(-2, -2));
        skip = new Button(this);
        skip.setText("Открыть без новых моделей");
        skip.setVisibility(View.GONE);
        skip.setOnClickListener(v -> {
            skipped = true;
            phase = Phase.READY;
            refresh.run();
        });
        body.addView(skip, new LinearLayout.LayoutParams(-2, -2));
        setContentView(body);
        prepare(getApplicationContext());
    }

    private final Runnable refresh = new Runnable() {
        @Override public void run() {
            if (isFinishing() || isDestroyed() || launched) return;
            Phase state = phase;
            if (state == Phase.READY) {
                launched = true;
                Intent intent = new Intent().setClassName(BootstrapActivity.this, "dev.nikita.voice.MainActivity");
                if (sharedAudioUri != null) {
                    intent.putExtra("import_audio_uri", sharedAudioUri);
                    intent.setClipData(ClipData.newRawUri("audio", sharedAudioUri));
                    intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
                }
                startActivity(intent);
                finish();
                return;
            }
            if (state == Phase.DOWNLOADING) {
                ModelDownloads store = ModelDownloads.get(getApplicationContext());
                if (store != null && store.missing().isEmpty()) {
                    phase = Phase.READY;
                    handler.post(this);
                    return;
                }
                if (store != null && !store.busy()) {
                    String error = store.error();
                    problem = (error.isEmpty() ? "Не удалось скачать модели." : error) +
                            " Проверьте интернет и нажмите «Повторить». Уже скачанное сохранится.";
                    phase = Phase.FAILED;
                    handler.post(this);
                    return;
                }
                kotlin.Pair<Long, Long> progress = store == null ? new kotlin.Pair<>(0L, 1L) : store.progress();
                long done = progress.getFirst(), total = Math.max(1L, progress.getSecond());
                heading.setText("Скачиваем модели");
                detail.setText("Один раз скачиваем переводчик NLLB 1.3B, распознавание русской речи GigaAM и голоса Piper. " +
                        "Потом приложение работает без интернета.\n\n" + gigabytes(done) + " из " + gigabytes(total) + " ГБ");
                bar.setVisibility(View.VISIBLE);
                bar.setIndeterminate(false);
                bar.setProgress((int) (100 * done / total));
                retry.setVisibility(View.GONE);
                skip.setVisibility(View.GONE);
                handler.postDelayed(this, 500);
                return;
            }
            if (state == Phase.FAILED) {
                heading.setText("Подготовка прервана");
                detail.setText(problem);
                bar.setVisibility(View.GONE);
                retry.setVisibility(View.VISIBLE);
                ModelDownloads store = ModelDownloads.get(getApplicationContext());
                skip.setVisibility(store != null && !store.missing().isEmpty() && extracted ? View.VISIBLE : View.GONE);
                return;
            }
            int p = percent;
            heading.setText("Подготовка переводчика");
            detail.setText(p < 0 ? "Проверяем модели на устройстве…" :
                    "Сохраняем встроенные модели для работы без интернета. " + p + "%");
            bar.setVisibility(View.VISIBLE);
            bar.setIndeterminate(p < 0);
            if (p >= 0) bar.setProgress(p);
            retry.setVisibility(View.GONE);
            skip.setVisibility(View.GONE);
            handler.postDelayed(this, 220);
        }
    };

    @Override protected void onResume() {
        super.onResume();
        refresh.run();
    }

    @Override protected void onPause() {
        handler.removeCallbacks(refresh);
        super.onPause();
    }
}
