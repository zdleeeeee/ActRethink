package org.mcuwatcher;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.phys.Vec3;

final class WatcherModel {
    static final Gson JSON = new Gson();
    private static final Set<String> FAMILIES = Set.of("craft", "make", "combat", "mine", "explore");
    private static final Set<String> SCOPES = Set.of("objective", "bounded", "partial");

    static Map<String, Definition> load(Path file) throws IOException {
        var resource = file == null ? WatcherModel.class.getResourceAsStream("/microeval/watcher_catalog.json")
                : Files.newInputStream(file);
        if (resource == null) throw new IOException("Missing bundled watcher task catalog");
        try (var reader = new InputStreamReader(resource, StandardCharsets.UTF_8)) {
            var bundle = JsonParser.parseReader(reader).getAsJsonObject();
            if (integer(bundle, "schema", 0) != 1) throw new IOException("Unsupported watcher catalog schema");
            if (!"26.3".equals(string(bundle, "minecraft", "26.3"))) throw new IOException("Expected a Minecraft 26.3 task pack");
            var tasks = new LinkedHashMap<String, Definition>();
            for (var element : bundle.getAsJsonArray("tasks")) {
                var definition = JSON.fromJson(element, Definition.class);
                validateDefinition(definition);
                if (tasks.putIfAbsent(definition.id, definition) != null)
                    throw new IOException("Duplicate task " + definition.id);
            }
            return tasks;
        }
    }

    private static boolean validId(String id) { return id != null && id.matches("[a-z][a-z0-9_]*"); }

    private static void validateDefinition(Definition task) throws IOException {
        if (task == null) throw new IOException("Missing task definition");
        if (!validId(task.id) || task.family == null || !FAMILIES.contains(task.family)
                || task.title == null || task.title.isBlank() || task.steps == null || task.steps.isEmpty()
                || task.seconds < 1 || !SCOPES.contains(task.scope)
                || task.start.length != 3 || !Arrays.stream(task.start).allMatch(Double::isFinite))
            throw new IOException("Invalid task definition " + task.id);
        var goals = new HashSet<String>();
        for (Goal goal : task.steps) {
            if (goal == null || !validId(goal.id) || !goals.add(goal.id) || goal.label == null || goal.label.isBlank()
                    || goal.checks == null || goal.checks.isEmpty() || goal.hold < 1)
                throw new IOException("Invalid or duplicate checkpoint in task " + task.id);
        }
    }

    record Definition(String id, String family, String title, List<Goal> steps, List<String> setup,
                      List<JsonObject> ready, List<JsonObject> hud, double[] start, float yaw, float pitch,
                      int seconds, int[] map_marker, int[] frame, String scope) {
        Definition {
            if (setup == null) setup = List.of();
            if (ready == null) ready = List.of();
            if (hud == null) hud = List.of();
            if (start == null) start = new double[] {0.5, 92, 0.5};
            if (seconds == 0) seconds = 75;
            if (scope == null) scope = "objective";
        }
    }

    record Goal(String id, String label, String condition, List<JsonObject> checks, int hold) {
        Goal { if (hold == 0) hold = 1; }
    }

    record Event(int seq, int tick, long elapsed, String kind, JsonObject values) {}

    record Split(String id, int tick, long ms) {}

    record View(int run, Definition task, long started, String status, long finished, List<Split> splits, String live) {}

    static final class Run {
        final int id;
        final String variant;
        final Definition definition;
        final ServerPlayer actor;
        final ServerLevel level;
        final int startTick;
        final long started = System.nanoTime();
        final Map<String, JsonElement> bindings = new LinkedHashMap<>();
        final Map<String, Integer> baseline = new HashMap<>();
        final Map<String, List<Entity>> targets = new HashMap<>();
        final List<Event> events = new ArrayList<>();
        final List<Split> splits = new ArrayList<>();
        final Map<Entity, Float> previousHealth = new HashMap<>();
        Vec3 previousPosition;
        BlockPos lastUse;
        double travel;
        int cursor;
        int holds;
        int nextEvent;
        String status = "running";
        long finishMs;

        Run(int id, String variant, Definition definition, ServerPlayer actor) {
            this.id = id;
            this.variant = variant;
            this.definition = definition;
            this.actor = actor;
            this.level = actor.level();
            this.startTick = level.getServer().getTickCount();
            this.previousPosition = actor.position();
        }

        boolean running() { return "running".equals(status); }
        int ticks() { return level.getServer().getTickCount() - startTick; }
        long elapsed() { return (System.nanoTime() - started) / 1_000_000; }
    }

    static String string(JsonObject object, String key, String fallback) {
        var value = object.get(key);
        return value == null || value.isJsonNull() ? fallback : value.getAsString();
    }

    static int integer(JsonObject object, String key, int fallback) {
        return object.has(key) ? object.get(key).getAsInt() : fallback;
    }

    static double number(JsonObject object, String key, double fallback) {
        return object.has(key) ? object.get(key).getAsDouble() : fallback;
    }

    static boolean bool(JsonObject object, String key, boolean fallback) {
        return object.has(key) ? object.get(key).getAsBoolean() : fallback;
    }

    static JsonArray array(JsonObject object, String name) {
        return object.has(name) ? object.getAsJsonArray(name) : new JsonArray();
    }

    static JsonObject object(JsonObject object, String name) {
        return object.has(name) ? object.getAsJsonObject(name) : new JsonObject();
    }

    static JsonElement value(JsonObject object, String name) {
        return object.has(name) ? object.get(name) : JsonNull.INSTANCE;
    }

    static BlockPos pos(JsonElement value) {
        var xyz = value.getAsJsonArray();
        return new BlockPos(xyz.get(0).getAsInt(), xyz.get(1).getAsInt(), xyz.get(2).getAsInt());
    }

    static BlockPos pos(JsonObject object, String key) { return pos(object.get(key)); }
    static List<Integer> xyz(BlockPos position) { return List.of(position.getX(), position.getY(), position.getZ()); }
    static List<Double> xyz(Vec3 position) { return List.of(position.x, position.y, position.z); }
}
