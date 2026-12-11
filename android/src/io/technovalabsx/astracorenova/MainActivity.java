package io.technovalabsx.astracorenova;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.os.Build;
import android.os.SystemClock;
import android.graphics.Color;
import android.graphics.Insets;
import android.view.View;
import android.view.Gravity;
import android.view.WindowInsets;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Button;
import android.webkit.CookieManager;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceError;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import java.util.ArrayList;

public final class MainActivity extends Activity {
    private static final String HOST = "astracore-nova.vercel.app";
    private static final String APP = "https://" + HOST + "/web/workspace/launch.html";
    private static final int FILE_REQUEST = 41;
    private WebView web;
    private LinearLayout launch;
    private TextView launchNote;
    private Button retry;
    private long openedAt;
    private boolean entryFailed;
    private void loadEntry() {
        entryFailed = false;
        openedAt = SystemClock.uptimeMillis();
        launch.setVisibility(View.VISIBLE);
        retry.setVisibility(View.GONE);
        launchNote.setText("");
        web.loadUrl(APP);
    }
    private void unavailable() {
        entryFailed = true;
        launch.setVisibility(View.VISIBLE);
        launchNote.setText("Could not open sign-in. Check your connection and try again.");
        retry.setVisibility(View.VISIBLE);
    }
    private ValueCallback<Uri[]> selected;
    private static boolean allowed(Uri uri) {
        if (uri == null || !"https".equals(uri.getScheme()) || !HOST.equals(uri.getHost())
                || uri.getUserInfo() != null || (uri.getPort() != -1 && uri.getPort() != 443)) return false;
        String path = uri.getPath();
        return "/web/workspace/launch.html".equals(path) && uri.getQuery() == null;
    }
    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        web = new WebView(this);
        FrameLayout shell = new FrameLayout(this);
        shell.setBackgroundColor(Color.WHITE);
        shell.addView(web, new FrameLayout.LayoutParams(-1, -1));
        launch = new LinearLayout(this);
        launch.setOrientation(LinearLayout.VERTICAL);
        launch.setGravity(Gravity.CENTER);
        launch.setBackgroundColor(Color.WHITE);
        launch.setClickable(true);
        int gutter = Math.round(20f * getResources().getDisplayMetrics().density);
        int artwork = Math.round(242f * getResources().getDisplayMetrics().density);
        ImageView logo = new ImageView(this);
        int logoId = getResources().getIdentifier("astracorenova_splash", "drawable", getPackageName());
        logo.setImageResource(logoId);
        logo.setContentDescription("AstraCoreNova by TechNova Labs");
        logo.setScaleType(ImageView.ScaleType.FIT_CENTER);
        launch.addView(logo, new LinearLayout.LayoutParams(artwork, artwork));
        launchNote = new TextView(this);
        launchNote.setGravity(Gravity.CENTER);
        launchNote.setPadding(gutter, 0, gutter, 0);
        launch.addView(launchNote, new LinearLayout.LayoutParams(-1, -2));
        retry = new Button(this);
        retry.setText("Retry sign-in");
        retry.setOnClickListener(v -> loadEntry());
        launch.addView(retry);
        shell.addView(launch, new FrameLayout.LayoutParams(-1, -1));
        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            shell.setOnApplyWindowInsetsListener((v, windowInsets) -> {
                Insets in = windowInsets.getInsets(WindowInsets.Type.systemBars()
                            | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                v.setPadding(in.left, in.top, in.right, in.bottom);
                return WindowInsets.CONSUMED;
            });
        } else {
            shell.setFitsSystemWindows(true);
        }
        getWindow().setStatusBarColor(Color.WHITE);
        getWindow().setNavigationBarColor(Color.WHITE);
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR
                | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        setContentView(shell);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setJavaScriptCanOpenWindowsAutomatically(false);
        settings.setSupportMultipleWindows(false);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, false);
        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return !allowed(request.getUrl());
            }
            @Override public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) unavailable();
            }
            @Override public void onReceivedHttpError(WebView view, WebResourceRequest request, android.webkit.WebResourceResponse error) {
                if (request.isForMainFrame()) unavailable();
            }
            @Override public void onPageCommitVisible(WebView view, String url) {
                if (!allowed(Uri.parse(url))) return;
                long launchId = openedAt;
                launch.postDelayed(() -> {
                    if (!entryFailed && launchId == openedAt && !isFinishing())
                        launch.setVisibility(View.GONE);
                }, Math.max(0L, 700 - (SystemClock.uptimeMillis() - launchId)));
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView source, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (!allowed(Uri.parse(source.getUrl() == null ? "" : source.getUrl()))) {
                    callback.onReceiveValue(null);
                    return true;
                }
                if (selected != null) selected.onReceiveValue(null);
                selected = callback;
                try {
                    startActivityForResult(params.createIntent(), FILE_REQUEST);
                } catch (ActivityNotFoundException | SecurityException e) {
                    selected.onReceiveValue(null);
                    selected = null;
                }
                return true;
            }
        });
        loadEntry();
    }
    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != FILE_REQUEST || selected == null) return;
        ValueCallback<Uri[]> callback = selected;
        selected = null;
        ArrayList<Uri> safe = new ArrayList<>();
        if (resultCode == RESULT_OK && data != null && data.getClipData() != null) {
            for (int i = 0; i < data.getClipData().getItemCount() && safe.size() < 3; i++) {
                Uri uri = data.getClipData().getItemAt(i).getUri();
                if (uri != null && "content".equals(uri.getScheme())) safe.add(uri);
            }
        } else {
            Uri[] values = WebChromeClient.FileChooserParams.parseResult(resultCode, data);
            if (values != null) for (Uri uri : values)
                if (safe.size() < 3 && uri != null && "content".equals(uri.getScheme())) safe.add(uri);
        }
        callback.onReceiveValue(safe.isEmpty() ? null : safe.toArray(new Uri[0]));
    }
    @Override protected void onDestroy() {
        if (selected != null) { selected.onReceiveValue(null); selected = null; }
        if (web != null) { web.destroy(); web = null; }
        super.onDestroy();
    }
}
