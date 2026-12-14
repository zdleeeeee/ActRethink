package org.mcuwatcher;

import com.redlimerl.speedrunigt.timer.InGameTimer;
import com.redlimerl.speedrunigt.timer.category.RunCategory;
import com.redlimerl.speedrunigt.timer.running.RunType;
import java.util.Map;

final class SpeedRunTimeline implements WatcherTimeline {
    private static RunCategory category;

    @Override
    public void start() {
        if (category == null) {
            category = new RunCategory("mcuwatcher", "", "MCU Watcher");
            RunCategory.registerCategory(category);
        }
        InGameTimer.start("MCU Watcher", RunType.OLD_WORLD);
        var timer = InGameTimer.getInstance();
        timer.setCategory(category, false);
        timer.setWriteFiles(false);
        timer.updateFirstInput();
        timer.setPause(false, "watcher_start");
    }

    @Override
    public Map<String, ?> split(String task, String goal) {
        var timer = InGameTimer.getInstance();
        boolean inserted = timer.tryInsertNewTimeline("watch/" + task + "/" + goal);
        return Map.of("igt_ms", timer.getInGameTime(), "rta_ms", timer.getRealTimeAttack(), "inserted", inserted);
    }

    @Override
    public void stop(boolean passed) {
        if (passed) InGameTimer.complete();
        else InGameTimer.getInstance().setPause(true, "watcher_stop");
    }
}
