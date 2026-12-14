package org.mcuwatcher;

import static org.mcuwatcher.WatcherModel.*;

import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.logging.LogUtils;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Locale;
import java.util.UUID;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElementRegistry;
import net.fabricmc.fabric.api.client.rendering.v1.hud.VanillaHudElements;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.client.Minecraft;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.screens.inventory.InventoryScreen;
import net.minecraft.client.server.IntegratedServer;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.SharedSuggestionProvider;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.network.chat.Component;
import net.minecraft.network.protocol.game.ClientboundSetHeldSlotPacket;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.decoration.ItemFrame;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.MapItem;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.storage.LevelResource;
import net.minecraft.world.level.saveddata.maps.MapDecorationTypes;
import net.minecraft.world.level.saveddata.maps.MapItemSavedData;
import net.minecraft.world.phys.AABB;
import org.slf4j.Logger;

/** One task loader, server-side judge, HUD, and timeline for the complete catalog. */
public final class CatalogWatcher implements ClientModInitializer {
    private static final Logger LOGGER = LogUtils.getLogger();
    private static final String MARKER = "mcuwatcher-enabled";
    private static CatalogWatcher instance;
    private volatile Map<String, Definition> definitions;
    private volatile WatcherSettings settings;
    private PrintWriter trace;
    private Path configDir;
    private final String session = UUID.randomUUID().toString();
    private KeyMapping openMenu;
    private WatcherTimeline timeline;
    private volatile View view;
    private volatile boolean inventoryScreen;
    private Run run;
    private Request pending;
    private int runNumber;
    private long sequence;
    private int timerRun;
    private int timerSplits;
    private boolean timerStopped;

    private record Request(ServerPlayer player, Definition definition) {}

    @Override
    public void onInitializeClient() {
        String requested = System.getProperty("mcuwatcher.outputDir");
        instance = this;
        Path gameDirectory = Minecraft.getInstance().gameDirectory.toPath();
        configDir = gameDirectory.resolve("config/mcu-watcher");
        Path output = requested == null ? gameDirectory.resolve("mcu-watcher") : Path.of(requested);
        try {
            Files.createDirectories(output);
            String filename = requested == null ? "events.jsonl" : "catalog_trace.jsonl";
            trace = new PrintWriter(Files.newBufferedWriter(output.resolve(filename),
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND));
            loadOnStartup();
        } catch (IOException error) {
            throw new IllegalStateException(error);
        }
        WatcherEvents.register();
        registerCommands();
        var category = KeyMapping.Category.register(Identifier.fromNamespaceAndPath("mcuwatcher", "controls"));
        openMenu = KeyMappingHelper.registerKeyMapping(new KeyMapping(
                "key.mcuwatcher.menu", InputConstants.Type.KEYBOARD, InputConstants.KEY_F8, category));
        HudElementRegistry.attachElementBefore(VanillaHudElements.CHAT, Identifier.fromNamespaceAndPath("microeval", "catalog"),
                (graphics, delta) -> draw(graphics));
        ClientTickEvents.END_CLIENT_TICK.register(this::clientTick);
        ServerTickEvents.END_SERVER_TICK.register(server -> {
            if (!(server instanceof IntegratedServer integrated)) return;
            if (pending != null) {
                var request = pending;
                pending = null;
                try {
                    begin(request.player, request.definition, "manual");
                    request.player.sendSystemMessage(Component.literal("Watcher running: " + request.definition.id()));
                } catch (RuntimeException error) {
                    log("setup_failed", null, Map.of("requested", request.definition.id(), "reason", error.toString()));
                    request.player.sendSystemMessage(Component.literal("Watcher setup failed: " + error.getMessage()));
                }
            }
            if (run != null && run.running() && !"fixture".equals(run.variant) && run.level.getServer() == integrated) tick(run);
        });
        ServerLifecycleEvents.SERVER_STOPPING.register(server -> {
            if (run != null && run.running() && run.level.getServer() == server) finish(run, "aborted", "world_closed");
            pending = null;
            view = null;
        });
    }

    private void loadOnStartup() throws IOException {
        try {
            reload();
        } catch (IOException | RuntimeException error) {
            if (System.getProperty("mcuwatcher.catalog") != null) throw error;
            definitions = java.util.Collections.unmodifiableMap(WatcherModel.load(null));
            definitions.values().forEach(WatcherSensors::validate);
            settings = WatcherSettings.DEFAULTS;
            reportConfigError(error);
            log("catalog_loaded", null, Map.of("tasks", definitions.size(), "built_in_fallback", true));
        }
    }

    private void reportConfigError(Exception error) {
        LOGGER.warn("Could not apply MCU Watcher configuration in {}", configDir, error);
        log("config_error", null, Map.of("reason", error.toString()));
    }

    private void reload() throws IOException {
        String file = System.getProperty("mcuwatcher.catalog");
        var loaded = WatcherModel.load(file == null ? null : Path.of(file));
        if (file == null) {
            Path folder = configDir.resolve("tasks");
            Files.createDirectories(folder);
            var overridden = new java.util.HashSet<String>();
            try (var files = Files.list(folder)) {
                for (Path pack : files.filter(p -> p.getFileName().toString().endsWith(".json")).sorted().toList()) {
                    Map<String, Definition> definitions;
                    try {
                        definitions = WatcherModel.load(pack);
                        definitions.values().forEach(WatcherSensors::validate);
                    } catch (IOException | RuntimeException error) {
                        throw new IOException("Task pack " + pack.getFileName() + ": " + error.getMessage(), error);
                    }
                    for (String id : definitions.keySet())
                        if (!overridden.add(id)) throw new IOException("Duplicate custom task " + id + " in " + pack.getFileName());
                    loaded.putAll(definitions);
                }
            }
        }
        loaded.values().forEach(WatcherSensors::validate);
        var next = WatcherSettings.load(configDir.resolve("settings.json"));
        definitions = java.util.Collections.unmodifiableMap(loaded);
        settings = next;
        log("catalog_loaded", null, Map.of("tasks", definitions.size()));
    }

    private int request(CommandSourceStack source, String id) throws com.mojang.brigadier.exceptions.CommandSyntaxException {
        var player = source.getPlayerOrException();
        var definition = definitions.get(id);
        if (definition == null) {
            source.sendFailure(Component.translatable("mcuwatcher.unknown_task", id));
            return 0;
        }
        try {
            ensurePrivate(player);
        } catch (IllegalStateException problem) {
            source.sendFailure(Component.literal(problem.getMessage()));
            return 0;
        }
        pending = new Request(player, definition);
        return 1;
    }

    private void registerCommands() {
        CommandRegistrationCallback.EVENT.register((dispatcher, registry, environment) -> {
            var root = Commands.literal("mcu_watch");
            root.executes(context -> {
                context.getSource().sendSuccess(() -> Component.translatable("mcuwatcher.help"), false);
                return 1;
            });
            root.then(Commands.literal("start").then(taskArgument()));
            root.then(taskArgument());
            root.then(Commands.literal("enable").requires(Commands.hasPermission(Commands.LEVEL_GAMEMASTERS)).executes(context -> {
                var player = context.getSource().getPlayerOrException();
                try {
                    enableExam(player);
                    context.getSource().sendSuccess(() -> Component.translatable("mcuwatcher.enabled"), false);
                    return 1;
                } catch (IOException | IllegalStateException error) {
                    context.getSource().sendFailure(Component.literal(error.getMessage()));
                    return 0;
                }
            }));
            root.then(Commands.literal("reload").requires(Commands.hasPermission(Commands.LEVEL_GAMEMASTERS)).executes(context -> {
                try {
                    reload();
                    context.getSource().sendSuccess(() -> Component.translatable("mcuwatcher.reloaded", definitions.size()), false);
                    return 1;
                } catch (IOException | RuntimeException error) {
                    reportConfigError(error);
                    context.getSource().sendFailure(Component.literal("MCU Watcher: " + error.getMessage()));
                    return 0;
                }
            }));
            root.then(Commands.literal("stop").executes(context -> {
                var player = context.getSource().getPlayerOrException();
                if (pending != null && pending.player == player) pending = null;
                if (run != null && run.actor == player && run.running()) finish(run, "aborted", "manual_stop");
                return 1;
            }));
            root.then(Commands.literal("status").executes(context -> {
                var player = context.getSource().getPlayerOrException();
                String status = run == null || run.actor != player ? "No watcher run"
                        : run.definition.id() + " " + run.status + " " + run.splits.size() + "/" + run.definition.steps().size();
                context.getSource().sendSuccess(() -> Component.literal(status), false);
                return 1;
            }));
            dispatcher.register(root);
        });
    }

    private com.mojang.brigadier.builder.RequiredArgumentBuilder<CommandSourceStack, String> taskArgument() {
        return Commands.argument("task", StringArgumentType.word())
                .suggests((context, suggestions) -> SharedSuggestionProvider.suggest(definitions.keySet(), suggestions))
                .executes(context -> request(context.getSource(), StringArgumentType.getString(context, "task")));
    }

    public static CatalogWatcher instance() { return instance; }

    static Run active() {
        return instance == null || instance.run == null || !instance.run.running() ? null : instance.run;
    }

    Map<String, Definition> definitions() { return definitions; }
    View snapshot() { return view; }
    WatcherSettings settings() { return settings; }

    void toggleHud() {
        var updated = settings.withHud(!settings.hudVisible());
        try {
            updated.save(configDir.resolve("settings.json"));
            settings = updated;
        } catch (IOException error) {
            Minecraft.getInstance().player.sendSystemMessage(Component.literal("MCU Watcher: " + error.getMessage()));
        }
    }

    private static IntegratedServer host(ServerPlayer player) {
        if (!(player.level().getServer() instanceof IntegratedServer server) || server.isPublished()
                || server.getPlayerList().getPlayerCount() != 1
                || !Level.OVERWORLD.equals(player.level().dimension())) {
            throw new IllegalStateException("Open an unpublished single-player exam world in the Overworld");
        }
        return server;
    }

    static boolean examEnabled(IntegratedServer server) {
        return server != null && !server.isPublished() && Files.isRegularFile(server.getWorldPath(LevelResource.ROOT).resolve(MARKER));
    }

    static void enableExam(ServerPlayer player) throws IOException {
        Files.writeString(host(player).getWorldPath(LevelResource.ROOT).resolve(MARKER), "MCU Watcher arena enabled\n");
    }

    private static void ensurePrivate(ServerPlayer player) {
        if (!examEnabled(host(player))) throw new IllegalStateException("Enable this exam world with /mcu_watch enable");
    }

    Run begin(ServerPlayer player, Definition definition, String variant) {
        ensurePrivate(player);
        if (run != null && run.running()) finish(run, "aborted", "new_run");
        setup(player, definition);
        var current = new Run(++runNumber, variant, definition, player);
        for (Entity entity : current.level.getEntitiesOfClass(Entity.class, area(definition), e -> !WatcherEvents.role(e).isEmpty())) {
            current.targets.computeIfAbsent(WatcherEvents.role(entity), key -> new ArrayList<>()).add(entity);
        }
        current.definition.steps().forEach(goal -> WatcherSensors.prime(current, goal.checks()));
        var ready = assertReady(current);
        run = current;
        log("started", current, Map.of("variant", variant, "player", WatcherSensors.playerState(current),
                "setup_checks", ready.evidence, "start_tick", current.startTick,
                "scope", definition.scope(),
                "goals", definition.steps().stream().map(Goal::id).toList()));
        publish(current);
        return current;
    }

    static WatcherSensors.Match assertReady(Run current) {
        var definition = current.definition;
        var ready = WatcherSensors.all(current, definition.ready(), Map.of(), 0, false);
        if (ready == null) {
            var failed = definition.ready().stream().filter(c ->
                    WatcherSensors.all(current, List.of(c), Map.of(), 0, false) == null).toList();
            throw new IllegalStateException("Initial state for " + definition.id() + " failed checks " + failed);
        }
        return ready;
    }

    static AABB area(Definition definition) {
        double y = definition.start()[1];
        return new AABB(-10, Math.max(y - 5, -64), -6, 11, y + 11, 19);
    }

    private static void setup(ServerPlayer player, Definition definition) {
        var level = player.level();
        var area = area(definition);
        var y = (int) definition.start()[1];
        var lo = BlockPos.containing(area.minX, area.minY, area.minZ);
        var hi = BlockPos.containing(area.maxX - 1, area.maxY - 1, area.maxZ - 1);
        if (!level.hasChunksAt(lo, hi)) throw new IllegalStateException("Wait for the exam chunks to load");
        level.getEntitiesOfClass(Entity.class, area, candidate -> !(candidate instanceof Player)).forEach(Entity::discard);
        player.closeContainer();
        for (String cmd : List.of("gamerule minecraft:spawn_mobs false", "gamerule minecraft:advance_time false",
                "gamerule minecraft:keep_inventory true", "gamerule minecraft:show_advancement_messages false",
                "gamerule minecraft:mob_griefing false", "difficulty normal", "weather clear", "time set day",
                "gamemode survival @s", "effect clear @s", "clear @s", "experience set @s 0 levels", "experience set @s 0 points",
                "fill -10 " + lo.getY() + " -6 10 " + hi.getY() + " 18 minecraft:air",
                "fill -10 " + (y - 1) + " -6 10 " + (y - 1) + " 18 minecraft:smooth_stone",
                "fill -10 " + Math.max(-64, y - 4) + " -6 10 " + (y - 2) + " 18 minecraft:stone")) {
            perform(player, cmd, false);
        }
        if ("combat".equals(definition.family())) {
            for (String wall : List.of("-10 " + y + " -6 -10 " + (y + 3) + " 18",
                    "10 " + y + " -6 10 " + (y + 3) + " 18",
                    "-10 " + y + " -6 10 " + (y + 3) + " -6",
                    "-10 " + y + " 18 10 " + (y + 3) + " 18")) {
                perform(player, "fill " + wall + " minecraft:polished_blackstone_bricks", false);
            }
        }
        player.setHealth(player.getMaxHealth());
        player.getFoodData().setFoodLevel(20);
        player.setAirSupply(player.getMaxAirSupply());
        for (String command : definition.setup()) perform(player, command,
                !(command.startsWith("fill ") || command.startsWith("setblock ") || command.startsWith("gamerule ")
                        || command.startsWith("fillbiome ")));
        if (definition.frame() != null) {
            var spec = definition.frame();
            var frame = new ItemFrame(level, new BlockPos(spec[0], spec[1], spec[2]), Direction.NORTH);
            frame.addTag("mw_target");
            if (!frame.survives() || !level.addFreshEntity(frame)) throw new IllegalStateException("Invalid item-frame support");
        }
        if (definition.map_marker() != null) {
            var marker = definition.map_marker();
            var pos = new BlockPos(marker[0], marker[1], marker[2]);
            var map = MapItem.create(level, pos.getX(), pos.getZ(), (byte) 0, true, false);
            MapItemSavedData.addTargetDecoration(map, pos, "mcu_treasure", MapDecorationTypes.TARGET_X);
            if (!player.getInventory().add(map)) throw new IllegalStateException("Could not fit the treasure map in the inventory");
        }
        var start = definition.start();
        perform(player, String.format(Locale.ROOT, "tp @s %.3f %.3f %.3f %.3f %.3f",
                start[0], start[1], start[2], definition.yaw(), definition.pitch()), true);
        player.getInventory().setSelectedSlot(0);
        player.connection.send(new ClientboundSetHeldSlotPacket(0));
    }

    static void perform(ServerPlayer player, String command, boolean requireSuccess) {
        var commands = player.level().getServer().getCommands();
        boolean[] success = {false};
        var source = player.createCommandSourceStack().withSuppressedOutput().withCallback((result, value) -> success[0] |= result);
        var parsed = commands.getDispatcher().parse(command, source);
        if (parsed.getReader().canRead()) throw new IllegalArgumentException("Invalid fixture command: " + command);
        commands.performCommand(parsed, command);
        if (requireSuccess && !success[0]) throw new IllegalStateException("Fixture command failed: " + command);
    }

    private void tick(Run current) {
        if (!current.actor.isAlive() || current.actor.isRemoved() || current.actor.level() != current.level) {
            finish(current, "failed", "player_unavailable");
            return;
        }
        if (current.ticks() >= current.definition.seconds() * 20L) {
            finish(current, "failed", "timeout");
            return;
        }
        var position = current.actor.position();
        double motion = position.distanceTo(current.previousPosition);
        if (motion < 1.25) current.travel += motion;
        current.previousPosition = position;
        var goals = current.definition.steps();
        while (current.splits.size() < goals.size()) {
            var goal = goals.get(current.splits.size());
            var matched = WatcherSensors.all(current, goal.checks(), current.bindings, current.cursor, inventoryScreen);
            if (matched == null) {
                current.holds = 0;
                break;
            }
            if (++current.holds < goal.hold()) break;
            current.holds = 0;
            current.cursor = matched.cursor;
            current.bindings.putAll(matched.bindings);
            var split = new Split(goal.id(), current.ticks(), current.elapsed());
            current.splits.add(split);
            log("split", current, Map.of("goal", split.id(), "step", current.splits.size(), "elapsed_ticks", split.tick(),
                    "server_tick", current.level.getServer().getTickCount(), "elapsed_ms", split.ms(),
                    "proof", matched.evidence, "bindings", current.bindings, "state", WatcherSensors.playerState(current)));
        }
        if (current.splits.size() == goals.size()) finish(current, "passed", "all_goals_met");
        else publish(current);
    }

    void finish(Run current, String status, String reason) {
        current.status = status;
        current.finishMs = current.elapsed();
        log("finished", current, Map.of("status", status, "reason", reason, "steps", current.splits.size(),
                "elapsed_ms", current.finishMs, "elapsed_ticks", current.ticks(), "events", current.events.size()));
        publish(current);
    }

    private void publish(Run current) {
        view = new View(current.id, current.definition, current.started, current.status, current.finishMs,
                List.copyOf(current.splits), WatcherSensors.live(current));
    }

    synchronized void log(String event, Run run, Map<String, ?> data) {
        var row = new LinkedHashMap<String, Object>();
        row.put("schema", 1);
        row.put("backend", "fabric-26.3");
        row.put("clock", "server_tick");
        row.put("session", session);
        row.put("seq", ++sequence);
        row.put("at_utc", Instant.now().toString());
        row.put("event", event);
        if (run != null) {
            row.put("run", run.id);
            row.put("task", run.definition.id());
        }
        row.putAll(data);
        trace.println(JSON.toJson(row));
        trace.flush();
    }

    private void clientTick(Minecraft game) {
        var server = game.getSingleplayerServer();
        inventoryScreen = game.gui.screen() instanceof InventoryScreen;
        while (openMenu.consumeClick()) {
            if (game.player != null && server != null && game.gui.screen() == null)
                game.gui.setScreen(new WatcherScreen(this));
        }
        View current = view;
        if (current == null || game.player == null || server == null) return;
        if (timerRun != current.run()) {
            timerRun = current.run();
            timerSplits = 0;
            timerStopped = false;
            timeline = WatcherTimeline.optional(settings.speedRunIgt());
            if (timeline != null) timeline.start();
        }
        if (timeline == null) return;
        while (timerSplits < current.splits().size()) {
            var split = current.splits().get(timerSplits++);
            var fields = new LinkedHashMap<String, Object>(timeline.split(current.task().id(), split.id()));
            fields.putAll(Map.of("run", current.run(), "task", current.task().id(), "goal", split.id(), "watcher_ms", split.ms()));
            log("timer_split", null, fields);
        }
        if (!timerStopped && !"running".equals(current.status())) {
            timerStopped = true;
            timeline.stop("passed".equals(current.status()));
        }
    }

    private void draw(GuiGraphicsExtractor graphics) {
        var current = view;
        var game = Minecraft.getInstance();
        var options = settings;
        if (!options.hudVisible() || current == null || game.player == null || game.getSingleplayerServer() == null) return;
        int y = 8, width = Math.min(238, graphics.guiWidth() - 16);
        int x = options.hudAnchor().equals("top-right") ? graphics.guiWidth() - width - 8 : 8;
        var font = game.font;
        int visible = Math.min(options.maxHudSteps(), current.task().steps().size());
        int start = Math.min(Math.max(0, current.splits().size() - 3), current.task().steps().size() - visible);
        int bottom = 68 + visible * 13;
        boolean running = "running".equals(current.status());
        int accent = running ? 0xffffcf89 : "passed".equals(current.status()) ? 0xff85e0ae : 0xffffa99a;
        graphics.fill(x, y, x + width, bottom, 0xe3121e20);
        graphics.fill(x, y, x + width, y + 2, accent);
        graphics.text(font, "MCU WATCHER / " + current.run(), x + 8, 16, 0xff9baead, false);
        long ms = running ? (System.nanoTime() - current.started()) / 1_000_000 : current.finished();
        String clock = clock(ms);
        graphics.text(font, clock, x + width - 8 - font.width(clock), 16, accent, false);
        graphics.text(font, font.plainSubstrByWidth(current.task().title(), width - 16), x + 8, 30, 0xfff0f5f4, false);
        for (int slot = 0; slot < visible; slot++) {
            int i = start + slot;
            boolean done = i < current.splits().size();
            int row = 45 + slot * 13, color = done ? 0xff85e0ae : i == current.splits().size() ? accent : 0xff9baead;
            String title = font.plainSubstrByWidth(current.task().steps().get(i).label(), Math.max(12, width - 32 - font.width("00:00.00")));
            graphics.text(font, (done ? "+ " : "- ") + title, x + 8, row, color, false);
            if (done) {
                var time = clock(current.splits().get(i).ms());
                graphics.text(font, time, x + width - 8 - font.width(time), row, color, false);
            }
        }
        String line = running ? (options.showLiveState() ? current.live() : "") : current.status().toUpperCase(Locale.ROOT)
                + "  " + current.splits().size() + " / " + current.task().steps().size();
        graphics.text(font, font.plainSubstrByWidth(line, width - 16), x + 8, bottom - 14, accent, false);
    }

    private static String clock(long ms) {
        return String.format(Locale.ROOT, "%02d:%05.2f", ms / 60_000, (ms % 60_000) / 1000.0);
    }
}
