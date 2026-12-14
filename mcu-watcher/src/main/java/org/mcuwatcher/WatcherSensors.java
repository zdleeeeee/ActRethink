package org.mcuwatcher;

import static org.mcuwatcher.WatcherModel.*;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.Identifier;
import net.minecraft.stats.Stats;
import net.minecraft.world.Container;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.Leashable;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.animal.sheep.Sheep;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.InventoryMenu;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.alchemy.PotionContents;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.Property;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

/** Read-only observations. Checks update bindings only in the candidate Match. */
final class WatcherSensors {
    private static final Set<String> KINDS = Set.of("inventory", "equipment", "stat", "menu", "slot", "block", "shape",
            "coverage", "near", "region", "ray_block", "entity", "player", "using", "world_time", "light", "biome",
            "can_harvest", "nearby", "event", "any");

    static void validate(Definition definition) {
        definition.steps().forEach(goal -> goal.checks().forEach(WatcherSensors::validateCheck));
        definition.ready().forEach(WatcherSensors::validateCheck);
        definition.hud().stream().filter(c -> !"display_slot".equals(string(c, "kind", ""))).forEach(WatcherSensors::validateCheck);
    }

    private static void validateCheck(JsonObject condition) {
        String kind = string(condition, "kind", "");
        if (!KINDS.contains(kind)) throw new IllegalArgumentException("Unknown watcher check " + condition);
        if (condition.has("item") && BuiltInRegistries.ITEM.getOptional(Identifier.parse(string(condition, "item", ""))).isEmpty())
            throw new IllegalArgumentException("Unknown watcher item " + condition);
        for (var item : array(condition, "items")) {
            if (BuiltInRegistries.ITEM.getOptional(Identifier.parse(item.getAsString())).isEmpty())
                throw new IllegalArgumentException("Unknown watcher equipment " + condition);
        }
        for (String key : List.of("states", "blocks")) {
            for (var name : array(condition, key)) validateBlock(name.getAsString());
        }
        if (condition.has("block")) validateBlock(condition.get("block").getAsString());
        if ("nearby".equals(kind) && (integer(condition, "radius", 3) < 0 || integer(condition, "radius", 3) > 12
                || integer(condition, "vertical", 2) < 0 || integer(condition, "vertical", 2) > 6))
            throw new IllegalArgumentException("Nearby query exceeds the supported local volume " + condition);
        if (condition.has("pos") && !condition.get("pos").isJsonNull()) pos(condition, "pos");
        for (var coordinate : array(condition, "positions")) pos(coordinate);
        if ("any".equals(kind)) array(condition, "checks").forEach(c -> validateCheck(c.getAsJsonObject()));
    }

    private static void validateBlock(String spec) {
        var segments = spec.split("\\[", 2);
        var block = BuiltInRegistries.BLOCK.getOptional(Identifier.parse(segments[0])).orElseThrow(
                () -> new IllegalArgumentException("Unknown watcher block " + spec));
        if (segments.length == 1) return;
        for (String requirement : segments[1].substring(0, segments[1].length() - 1).split(",")) {
            var pair = requirement.split("=", 2);
            var property = block.getStateDefinition().getProperty(pair[0]);
            if (property == null || pair.length != 2 || property.getValue(pair[1]).isEmpty())
                throw new IllegalArgumentException("Unknown watcher block property " + spec);
        }
    }

    static final class Match {
        final Map<String, JsonElement> bindings;
        final List<Object> evidence = new ArrayList<>();
        int cursor;

        Match(Map<String, JsonElement> bindings, int cursor) {
            this.bindings = new LinkedHashMap<>(bindings);
            this.cursor = cursor;
        }
    }

    static Match all(Run run, List<JsonObject> checks, Map<String, JsonElement> bindings, int cursor, boolean inventoryScreen) {
        Match match = new Match(bindings, cursor);
        for (JsonObject condition : checks) {
            Object evidence = observe(run, condition, match, inventoryScreen);
            if (evidence == null) return null;
            match.evidence.add(Map.of("kind", condition.get("kind").getAsString(), "observed", evidence));
        }
        return match;
    }

    static void prime(Run run, List<JsonObject> conditions) {
        for (JsonObject condition : conditions) {
            switch (string(condition, "kind", "")) {
                case "inventory" -> run.baseline.putIfAbsent(stackKey(condition), count(run, condition));
                case "stat" -> run.baseline.putIfAbsent(statKey(condition), statValue(run, condition));
                case "any" -> prime(run, array(condition, "checks").asList().stream().map(JsonElement::getAsJsonObject).toList());
                default -> { }
            }
        }
    }

    private static Object observe(Run run, JsonObject c, Match match, boolean inventoryScreen) {
        return switch (string(c, "kind", "")) {
            case "inventory" -> inventory(run, c);
            case "equipment" -> equipment(run, c);
            case "stat" -> stat(run, c);
            case "menu" -> currentMenu(run, c, inventoryScreen);
            case "slot" -> slot(run, c);
            case "block" -> block(run, c);
            case "shape" -> shape(run, c, false);
            case "coverage" -> shape(run, c, true);
            case "near" -> near(run, c);
            case "region" -> region(run, c);
            case "ray_block" -> rayBlock(run, c);
            case "entity" -> entities(run, c, match.bindings);
            case "player" -> player(run, c);
            case "using" -> using(run, c);
            case "world_time" -> measured(c, run.level.getOverworldClockTime() % 24000L);
            case "light" -> light(run, c);
            case "biome" -> biome(run, c);
            case "can_harvest" -> canHarvest(run, c);
            case "nearby" -> nearby(run, c);
            case "event" -> event(run, c, match);
            case "any" -> any(run, c, match, inventoryScreen);
            default -> throw new IllegalArgumentException("Unsupported watcher observation " + c);
        };
    }

    private static Object any(Run run, JsonObject c, Match match, boolean inventoryScreen) {
        for (JsonElement option : array(c, "checks")) {
            var branch = new Match(match.bindings, match.cursor);
            var evidence = observe(run, option.getAsJsonObject(), branch, inventoryScreen);
            if (evidence != null) {
                match.bindings.putAll(branch.bindings);
                match.cursor = branch.cursor;
                return evidence;
            }
        }
        return null;
    }

    static String item(ItemStack stack) { return BuiltInRegistries.ITEM.getKey(stack.getItem()).toString(); }
    static String entityType(Entity entity) { return BuiltInRegistries.ENTITY_TYPE.getKey(entity.getType()).toString(); }
    static String blockName(BlockState state) { return BuiltInRegistries.BLOCK.getKey(state.getBlock()).toString(); }

    static String potion(ItemStack stack) {
        return stack.getOrDefault(DataComponents.POTION_CONTENTS, PotionContents.EMPTY).potion()
                .flatMap(Holder::unwrapKey).map(key -> key.identifier().toString()).orElse("");
    }

    static Map<String, Object> stack(ItemStack stack) {
        return Map.of("item", item(stack), "count", stack.getCount(), "potion", potion(stack), "enchanted", stack.isEnchanted());
    }

    private static boolean stackMatches(ItemStack stack, JsonObject expected) {
        return (!expected.has("item") || expected.get("item").getAsString().equals(item(stack)))
                && (!expected.has("items") || array(expected, "items").contains(JSON.toJsonTree(item(stack))))
                && (!expected.has("potion") || expected.get("potion").getAsString().equals(potion(stack)))
                && (!expected.has("enchanted") || expected.get("enchanted").getAsBoolean() == stack.isEnchanted());
    }

    private static String stackKey(JsonObject condition) {
        return "inventory/" + string(condition, "item", "") + "/" + string(condition, "potion", "")
                + "/" + string(condition, "enchanted", "");
    }

    static int count(Run run, JsonObject condition) {
        int total = 0;
        for (int index = 0; index < 36; index++) {
            ItemStack stack = run.actor.getInventory().getItem(index);
            if (stackMatches(stack, condition)) total += stack.getCount();
        }
        return total;
    }

    private static Object inventory(Run run, JsonObject c) {
        int total = count(run, c), before = run.baseline.getOrDefault(stackKey(c), total);
        int increase = integer(c, "increase", 0);
        return measured(c, total) != null && (increase == 0 || total - before >= increase)
                ? Map.of("item", c.get("item"), "count", total, "initial", before) : null;
    }

    private static Object equipment(Run run, JsonObject c) {
        var slot = EquipmentSlot.byName(string(c, "slot", "mainhand"));
        var held = run.actor.getItemBySlot(slot);
        return stackMatches(held, c) ? Map.of("slot", slot.getName(), "stack", stack(held)) : null;
    }

    private static String statKey(JsonObject condition) { return string(condition, "type", "") + "/" + string(condition, "key", ""); }

    private static int statValue(Run run, JsonObject c) {
        var id = Identifier.parse(string(c, "key", ""));
        var counter = run.actor.getStats();
        return switch (string(c, "type", "")) {
            case "used" -> counter.getValue(Stats.ITEM_USED, BuiltInRegistries.ITEM.getValue(id));
            case "crafted" -> counter.getValue(Stats.ITEM_CRAFTED, BuiltInRegistries.ITEM.getValue(id));
            case "picked_up" -> counter.getValue(Stats.ITEM_PICKED_UP, BuiltInRegistries.ITEM.getValue(id));
            case "mined" -> counter.getValue(Stats.BLOCK_MINED, BuiltInRegistries.BLOCK.getValue(id));
            case "custom" -> counter.getValue(Stats.CUSTOM, id);
            default -> throw new IllegalArgumentException("Unknown statistic " + c);
        };
    }

    private static Object stat(Run run, JsonObject c) {
        int current = statValue(run, c), initial = run.baseline.getOrDefault(statKey(c), current);
        return measured(c, current - initial) != null ? Map.of("stat", statKey(c), "initial", initial, "current", current) : null;
    }

    static String menuType(AbstractContainerMenu menu) {
        if (menu instanceof InventoryMenu) return "inventory";
        return BuiltInRegistries.MENU.getKey(menu.getType()).getPath();
    }

    private static Object currentMenu(Run run, JsonObject c, boolean inventoryScreen) {
        String kind = menuType(run.actor.containerMenu);
        if ("inventory".equals(kind) && !inventoryScreen) kind = "closed";
        return array(c, "types").contains(JSON.toJsonTree(kind)) ? Map.of("menu", kind, "id", run.actor.containerMenu.containerId) : null;
    }

    private static Object slot(Run run, JsonObject c) {
        var menu = run.actor.containerMenu;
        var requested = string(c, "menu", "");
        boolean blockMode = c.has("pos") && !c.get("pos").isJsonNull();
        boolean inventoryMode = "inventory".equals(string(c, "storage", ""));
        Container container = null;
        if (blockMode) {
            if (!(run.level.getBlockEntity(pos(c, "pos")) instanceof Container target)) return null;
            container = target;
        } else if (inventoryMode) {
            container = run.actor.getInventory();
        } else if (!requested.isEmpty() && !List.of(requested.split("\\|")).contains(menuType(menu))) return null;
        for (var index : array(c, "indices")) {
            int i = index.getAsInt();
            var stack = container == null ? (i < menu.slots.size() ? menu.getSlot(i).getItem() : ItemStack.EMPTY)
                    : (i < container.getContainerSize() ? container.getItem(i) : ItemStack.EMPTY);
            if (stackMatches(stack, c)) return Map.of("slot", i, "stack", stack(stack),
                    "container", blockMode ? xyz(pos(c, "pos")) : inventoryMode ? "player_inventory" : menuType(menu));
        }
        return null;
    }

    private static <T extends Comparable<T>> String property(BlockState state, Property<T> key) {
        return key.getName(state.getValue(key));
    }

    static boolean blockMatches(BlockState state, String spec) {
        int separator = spec.indexOf('[');
        String type = separator < 0 ? spec : spec.substring(0, separator);
        if (!type.equals(blockName(state)) && !("minecraft:air".equals(type) && state.isAir())) return false;
        if (separator < 0) return true;
        for (String option : spec.substring(separator + 1, spec.length() - 1).split(",")) {
            var pair = option.split("=", 2);
            var key = state.getBlock().getStateDefinition().getProperty(pair[0]);
            if (key == null || !pair[1].equals(property(state, key))) return false;
        }
        return true;
    }

    private static Object block(Run run, JsonObject c) {
        var position = pos(c, "pos");
        var state = run.level.getBlockState(position);
        return array(c, "states").asList().stream().anyMatch(s -> blockMatches(state, s.getAsString()))
                ? Map.of("pos", xyz(position), "state", state.toString()) : null;
    }

    private static Object shape(Run run, JsonObject c, boolean countOnly) {
        var states = array(c, countOnly ? "blocks" : "states");
        var results = new ArrayList<Map<String, Object>>();
        var types = new HashSet<String>();
        for (JsonElement point : array(c, "positions")) {
            BlockPos pos = pos(point);
            var state = run.level.getBlockState(pos);
            boolean found = states.asList().stream().anyMatch(s -> blockMatches(state, s.getAsString()));
            if (found && bool(c, "placed", false)) {
                found = run.events.stream().anyMatch(e -> "place".equals(e.kind()) && point.equals(e.values().get("pos"))
                        && JSON.toJsonTree(blockName(state)).equals(e.values().get("block")));
            }
            if (found) {
                results.add(Map.of("pos", xyz(pos), "state", state.toString()));
                types.add(blockName(state));
            } else if (!countOnly) return null;
        }
        return results.size() >= integer(c, "min", 0) && types.size() >= integer(c, "distinct", 0)
                ? Map.of("matched", results, "distinct_blocks", types.size()) : null;
    }

    private static Object near(Run run, JsonObject c) {
        BlockPos position = pos(c, "pos");
        double distance = run.actor.position().distanceTo(Vec3.atCenterOf(position));
        return distance <= number(c, "distance", 3) ? Map.of("pos", xyz(position), "distance", distance) : null;
    }

    private static Object region(Run run, JsonObject c) {
        BlockPos lo = pos(c, "lo"), hi = pos(c, "hi");
        Vec3 p = run.actor.position();
        return p.x >= lo.getX() && p.x <= hi.getX() && p.y >= lo.getY() && p.y <= hi.getY() && p.z >= lo.getZ() && p.z <= hi.getZ()
                ? Map.of("position", xyz(p), "lower", xyz(lo), "upper", xyz(hi)) : null;
    }

    private static BlockHitResult ray(Run run, double reach, boolean fluid) {
        Vec3 eye = run.actor.getEyePosition();
        return run.level.clip(new ClipContext(eye, eye.add(run.actor.getViewVector(1f).scale(reach)), ClipContext.Block.OUTLINE,
                fluid ? ClipContext.Fluid.ANY : ClipContext.Fluid.NONE, run.actor));
    }

    private static Object rayBlock(Run run, JsonObject c) {
        var hit = ray(run, number(c, "reach", 4.5), bool(c, "fluid", false));
        var position = hit.getBlockPos();
        return hit.getType() == HitResult.Type.BLOCK && position.equals(pos(c, "pos"))
                && blockMatches(run.level.getBlockState(position), string(c, "block", ""))
                ? Map.of("pos", xyz(position), "ray_distance", hit.getLocation().distanceTo(run.actor.getEyePosition())) : null;
    }

    private static Object entities(Run run, JsonObject c, Map<String, JsonElement> bindings) {
        var matching = new ArrayList<Map<String, Object>>();
        for (Entity entity : run.targets.getOrDefault(string(c, "role", "target"), List.of())) {
            if (entity.isRemoved() || (entity instanceof LivingEntity living && !living.isAlive())) continue;
            Vec3 eye = run.actor.getEyePosition();
            double range = number(c, "distance", Double.POSITIVE_INFINITY);
            if (bool(c, "looking", false)) {
                var point = entity.getBoundingBox().inflate(0.05).clip(eye, eye.add(run.actor.getViewVector(1).scale(range)));
                if (point.isEmpty() || (entity instanceof LivingEntity living && !run.actor.hasLineOfSight(living))) continue;
                var occlusion = ray(run, range, false);
                if (occlusion.getType() == HitResult.Type.BLOCK
                        && eye.distanceToSqr(occlusion.getLocation()) < eye.distanceToSqr(point.get())) continue;
            } else if (run.actor.distanceTo(entity) > range) continue;
            if (c.has("near") && entity.position().distanceTo(Vec3.atCenterOf(pos(c, "near"))) > number(c, "radius", 2)) continue;
            if (c.has("sheared") && (!(entity instanceof Sheep sheep) || sheep.isSheared() != bool(c, "sheared", false))) continue;
            if (bool(c, "hooked", false) && (run.actor.fishing == null || run.actor.fishing.getHookedIn() != entity)) continue;
            if (c.has("vehicle")) {
                var vehicle = entity.getVehicle();
                if (vehicle == null || !entityType(vehicle).equals(string(c, "vehicle", ""))) continue;
                if (c.has("vehicle_binding") && !contains(bindings.get(string(c, "vehicle_binding", "")),
                        JSON.toJsonTree(vehicle.getStringUUID()))) continue;
            }
            if (c.has("leashed_to")) {
                Entity holder = entity instanceof Leashable leashable ? leashable.getLeashHolder() : null;
                if (holder != run.actor && !("player_or_knot".equals(string(c, "leashed_to", "")) && holder != null
                        && "minecraft:leash_knot".equals(entityType(holder)) && c.has("near")
                        && holder.position().distanceTo(Vec3.atCenterOf(pos(c, "near"))) <= number(c, "radius", 2))) continue;
            }
            matching.add(Map.of("uuid", entity.getStringUUID(), "type", entityType(entity), "position", xyz(entity.position()),
                    "hp", entity instanceof LivingEntity living ? living.getHealth() : 0));
        }
        return matching.size() >= integer(c, "amount", 1) ? matching : null;
    }

    private static Object player(Run run, JsonObject c) {
        var player = run.actor;
        Object value = switch (string(c, "field", "")) {
            case "travel" -> run.travel;
            case "xp" -> player.experienceLevel;
            case "blocking" -> player.isBlocking();
            case "sleeping" -> player.isSleeping();
            case "sky" -> run.level.canSeeSky(player.blockPosition().above());
            case "pitch" -> player.getXRot();
            case "clear_ray" -> ray(run, 64, false).getType() == HitResult.Type.MISS;
            case "vehicle" -> player.getVehicle() == null ? "" : entityType(player.getVehicle());
            default -> throw new IllegalArgumentException("Unknown player field " + c);
        };
        return !c.has("value") || c.get("value").equals(JSON.toJsonTree(value))
                ? (value instanceof Number n ? measured(c, n) : value) : null;
    }

    private static Object using(Run run, JsonObject c) {
        var player = run.actor;
        return player.isUsingItem() && item(player.getUseItem()).equals(string(c, "item", ""))
                ? measured(c, player.getTicksUsingItem()) : null;
    }

    private static Object canHarvest(Run run, JsonObject c) {
        var position = pos(c, "pos");
        var state = run.level.getBlockState(position);
        return !state.isAir() && run.actor.hasCorrectToolForDrops(state)
                ? Map.of("block", blockName(state), "hand", item(run.actor.getMainHandItem())) : null;
    }

    private static Object nearby(Run run, JsonObject c) {
        int radius = integer(c, "radius", 3), vertical = integer(c, "vertical", 2);
        var center = c.has("pos") ? pos(c, "pos") : run.actor.blockPosition();
        var filters = array(c, "states").asList().stream().map(JsonElement::getAsString).toList();
        var found = new ArrayList<Map<String, Object>>();
        int total = 0;
        for (var position : BlockPos.betweenClosed(center.offset(-radius, -vertical, -radius), center.offset(radius, vertical, radius))) {
            if (!run.level.hasChunkAt(position)) continue;
            var state = run.level.getBlockState(position);
            if (filters.stream().anyMatch(filter -> blockMatches(state, filter))) {
                total++;
                if (found.size() < 12) found.add(Map.of("pos", xyz(position), "state", state.toString()));
            }
        }
        return total >= integer(c, "min", 1) ? Map.of("center", xyz(center), "total", total, "samples", found) : null;
    }

    private static Object light(Run run, JsonObject c) {
        var observations = new ArrayList<Map<String, Object>>();
        for (var value : array(c, "positions")) {
            var position = pos(value);
            var level = run.level.getBrightness(LightLayer.BLOCK, position);
            if (measured(c, level) != null) observations.add(Map.of("position", xyz(position), "light", level));
        }
        return observations.size() >= integer(c, "count", 1) ? observations : null;
    }

    private static Object biome(Run run, JsonObject c) {
        var actual = run.level.getBiome(run.actor.blockPosition()).unwrapKey().orElseThrow().identifier().toString();
        return string(c, "id", "").equals(actual) ? actual : null;
    }

    private static Number measured(JsonObject c, Number actual) {
        double value = actual.doubleValue();
        return value >= number(c, "min", Double.NEGATIVE_INFINITY) && value <= number(c, "max", Double.POSITIVE_INFINITY)
                ? actual : null;
    }

    private static Object event(Run run, JsonObject c, Match match) {
        String name = string(c, "event", "");
        String distinct = string(c, "distinct", "");
        int first = bool(c, "whole_run", false) ? 0 : match.cursor;
        var found = new ArrayList<Event>();
        var seen = new HashSet<JsonElement>();
        var filters = object(c, "filters");
        var links = object(c, "linked");
        for (Event event : run.events) {
            if (!name.equals(event.kind()) || event.seq() < first) continue;
            var fields = event.values();
            if (filters.entrySet().stream().anyMatch(entry -> !matches(entry.getValue(), fields.get(entry.getKey())))) continue;
            if (links.entrySet().stream().anyMatch(entry -> !contains(match.bindings.get(entry.getValue().getAsString()),
                    fields.get(entry.getKey())))) continue;
            if (!distinct.isEmpty() && !seen.add(fields.get(distinct))) continue;
            found.add(event);
        }
        if (found.size() < integer(c, "min", 1)) return null;
        var latest = found.getLast();
        for (var entry : object(c, "capture").entrySet()) {
            var captured = latest.values().get(entry.getKey());
            if (captured == null) return null;
            match.bindings.put(entry.getValue().getAsString(), captured);
        }
        match.cursor = Math.max(match.cursor, latest.seq());
        return found;
    }

    private static boolean matches(JsonElement expected, JsonElement actual) {
        if (actual == null) return false;
        if (!expected.isJsonObject()) return expected.equals(actual);
        JsonObject test = expected.getAsJsonObject();
        if (test.has("in")) return array(test, "in").contains(actual);
        if (test.has("contains")) return contains(actual, test.get("contains"));
        return actual.isJsonPrimitive() && actual.getAsJsonPrimitive().isNumber() && measured(test, actual.getAsDouble()) != null;
    }

    private static boolean contains(JsonElement value, JsonElement candidate) {
        return value != null && candidate != null && (value.isJsonArray() ? value.getAsJsonArray().contains(candidate) : value.equals(candidate));
    }

    static Map<String, Object> playerState(Run run) {
        var player = run.actor;
        return Map.of("uuid", player.getStringUUID(), "position", xyz(player.position()), "health", player.getHealth(),
                "hand", stack(player.getMainHandItem()), "offhand", stack(player.getOffhandItem()), "travel", run.travel);
    }

    static String live(Run run) {
        var cells = new ArrayList<String>();
        for (var c : run.definition.hud()) {
            switch (string(c, "kind", "")) {
                case "inventory" -> cells.add(shortId(string(c, "item", "")) + " " + count(run, c));
                case "block" -> cells.add(shortId(blockName(run.level.getBlockState(pos(c, "pos")))));
                case "shape" -> cells.add(array(c, "positions").asList().stream()
                        .map(p -> shortId(blockName(run.level.getBlockState(pos(p))))).reduce((a, b) -> a + "/" + b).orElse(""));
                case "slot" -> cells.add(slot(run, c) == null ? "output empty" : "output ready");
                case "display_slot" -> cells.add("grid: " + shortId(item(run.actor.containerMenu.getSlot(integer(c, "index", 0)).getItem())));
                case "entity" -> cells.add("Target " + run.targets.getOrDefault(string(c, "role", "target"), List.of()).stream()
                        .filter(e -> e instanceof LivingEntity).map(e -> Math.round(((LivingEntity) e).getHealth()) + " HP").toList());
                default -> { }
            }
        }
        return cells.isEmpty() ? "HP " + Math.round(run.actor.getHealth()) + "  |  " + shortId(item(run.actor.getMainHandItem()))
                : String.join("  |  ", cells);
    }

    private static String shortId(String id) { return id.replace("minecraft:", "").replace('_', ' '); }
}
