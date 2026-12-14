package org.mcuwatcher;

import net.fabricmc.loader.api.FabricLoader;
import java.util.Map;

interface WatcherTimeline {
    void start();
    Map<String, ?> split(String task, String goal);
    void stop(boolean passed);

    static WatcherTimeline optional(boolean enabled) {
        return enabled && FabricLoader.getInstance().isModLoaded("speedrunigt") ? new SpeedRunTimeline() : null;
    }
}
