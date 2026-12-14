package org.mcuwatcher;

import com.google.gson.GsonBuilder;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.mcuwatcher.WatcherModel.*;

record WatcherSettings(boolean hudVisible, String hudAnchor, int maxHudSteps, boolean showLiveState, boolean speedRunIgt) {
    static final WatcherSettings DEFAULTS = new WatcherSettings(true, "top-left", 8, true, true);

    static WatcherSettings load(Path path) throws IOException {
        if (!Files.exists(path)) {
            DEFAULTS.save(path);
            return DEFAULTS;
        }
        try (var reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            var json = JsonParser.parseReader(reader).getAsJsonObject();
            String anchor = string(json, "hudAnchor", DEFAULTS.hudAnchor);
            int steps = integer(json, "maxHudSteps", DEFAULTS.maxHudSteps);
            if ((!anchor.equals("top-left") && !anchor.equals("top-right")) || steps < 3 || steps > 10)
                throw new IllegalArgumentException("hudAnchor must be top-left or top-right; maxHudSteps must be 3–10");
            return new WatcherSettings(bool(json, "hudVisible", DEFAULTS.hudVisible), anchor, steps,
                    bool(json, "showLiveState", DEFAULTS.showLiveState), bool(json, "speedRunIgt", DEFAULTS.speedRunIgt));
        }
    }

    WatcherSettings withHud(boolean visible) {
        return new WatcherSettings(visible, hudAnchor, maxHudSteps, showLiveState, speedRunIgt);
    }

    void save(Path path) throws IOException {
        Files.createDirectories(path.getParent());
        Files.writeString(path, new GsonBuilder().setPrettyPrinting().create().toJson(this) + "\n", StandardCharsets.UTF_8);
    }
}
