package org.mcuwatcher;

import static org.mcuwatcher.WatcherModel.*;
import static org.mcuwatcher.WatcherSensors.*;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerEntityEvents;
import net.fabricmc.fabric.api.event.player.PlayerBlockBreakEvents;
import net.fabricmc.fabric.api.event.player.UseBlockCallback;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.animal.sheep.Sheep;
import net.minecraft.world.entity.decoration.ItemFrame;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.projectile.Projectile;
import net.minecraft.world.entity.projectile.arrow.AbstractArrow;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.context.BlockPlaceContext;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;

/** Normalizes native callbacks and mixins for every catalog task. */
public final class WatcherEvents {
    private static Harvest harvest;
    private static Shearing shearing;

    private record Harvest(Run run, BlockPos position, String oldBlock, String tool,
                           List<String> ids, List<String> items) {}
    private record Shearing(Run run, Sheep target, List<String> drops) {}

    static void register() {
        PlayerBlockBreakEvents.AFTER.register((level, who, position, old, blockEntity) -> {
            var run = playerRun(who);
            if (run != null) emit(run, "break", Map.of("pos", xyz(position), "block", blockName(old),
                    "tool", item(who.getMainHandItem()), "after", blockName(level.getBlockState(position))));
        });
        UseBlockCallback.EVENT.register((who, world, hand, hit) -> {
            var run = playerRun(who);
            if (run != null) {
                run.lastUse = hit.getBlockPos();
                emit(run, "use_block", Map.of("pos", xyz(hit.getBlockPos()), "item", item(who.getItemInHand(hand)),
                        "face", hit.getDirection().getName(), "attempt", true));
            }
            return InteractionResult.PASS;
        });
        ServerEntityEvents.ENTITY_LOAD.register(WatcherEvents::spawn);
        ServerLivingEntityEvents.ALLOW_DAMAGE.register((target, source, amount) -> {
            Run run = CatalogWatcher.active();
            if (run != null && relevant(run, target)) run.previousHealth.put(target, target.getHealth());
            return true;
        });
        ServerLivingEntityEvents.AFTER_DAMAGE.register((target, source, base, dealt, blocked) -> {
            Run run = CatalogWatcher.active();
            if (run == null || !relevant(run, target)) return;
            var before = run.previousHealth.remove(target);
            if (target == run.actor && blocked) {
                var held = run.actor.getUseItem();
                emit(run, "shield_block", Map.of("role", role(source.getEntity()), "item", item(held),
                        "incoming", base, "damage_after", dealt, "player_hp", target.getHealth()));
            }
            if (before != null && target.getHealth() < before) damage(run, target, source, before, "damage");
        });
        ServerLivingEntityEvents.AFTER_DEATH.register((target, source) -> {
            Run run = CatalogWatcher.active();
            if (run == null || !relevant(run, target)) return;
            var before = run.previousHealth.remove(target);
            if (before != null && before > target.getHealth()) damage(run, target, source, before, "damage");
            damage(run, target, source, before == null ? 0 : before, "death");
        });
    }

    private static boolean relevant(Run run, Entity entity) {
        return entity.level() == run.level && (entity == run.actor || !role(entity).isEmpty());
    }

    private static Run playerRun(Player player) {
        // Client predictions call several of the same methods.
        if (!(player instanceof net.minecraft.server.level.ServerPlayer)) return null;
        Run run = CatalogWatcher.active();
        return run != null && player == run.actor && player.level() == run.level ? run : null;
    }

    private static void emit(Run run, String kind, Map<String, ?> values) {
        run.events.add(new Event(++run.nextEvent, run.ticks(), run.elapsed(), kind, JSON.toJsonTree(values).getAsJsonObject()));
    }

    private static void spawn(Entity entity, ServerLevel level) {
        Run run = CatalogWatcher.active();
        if (run == null || run.level != level || !CatalogWatcher.area(run.definition).contains(entity.position())) return;
        if (entity instanceof ItemEntity drop && harvest != null && harvest.run == run) {
            harvest.ids.add(drop.getStringUUID());
            harvest.items.add(item(drop.getItem()));
        }
        if (entity instanceof ItemEntity drop && shearing != null && shearing.run == run) {
            shearing.drops.add(drop.getStringUUID());
        }
        var row = new LinkedHashMap<String, Object>();
        row.put("type", entityType(entity));
        row.put("uuid", entity.getStringUUID());
        row.put("pos", xyz(entity.blockPosition()));
        row.put("owner", entity instanceof Projectile shot && shot.getOwner() == run.actor);
        if (entity instanceof ItemFrame frame) row.put("support", xyz(frame.getPos().relative(frame.getDirection().getOpposite())));
        emit(run, "spawn", row);
    }

    private static void damage(Run run, LivingEntity target, DamageSource source, float before, String kind) {
        var direct = source.getDirectEntity();
        var owner = source.getEntity();
        boolean credited = owner == run.actor || (direct instanceof Projectile projectile && projectile.getOwner() == run.actor);
        var used = direct instanceof AbstractArrow arrow ? arrow.getWeaponItem() : null;
        String tool = item(used == null || used.isEmpty() ? run.actor.getMainHandItem() : used);
        if (direct != null && "minecraft:trident".equals(entityType(direct))) tool = "minecraft:trident";
        var record = new LinkedHashMap<String, Object>();
        record.put("uuid", target.getStringUUID());
        record.put("role", role(target));
        record.put("target_type", entityType(target));
        record.put("owner", credited);
        record.put("source_uuid", owner == null ? "" : owner.getStringUUID());
        record.put("style", direct instanceof Projectile ? "projectile" : direct == run.actor ? "melee" : "other");
        record.put("tool", tool);
        record.put("armor", armor(run));
        record.put("source", source.getMsgId());
        record.put("hp_before", before);
        record.put("hp", target.getHealth());
        emit(run, kind, record);
    }

    private static String armor(Run run) {
        String head = item(run.actor.getItemBySlot(EquipmentSlot.HEAD));
        if (!head.endsWith("_helmet")) return "";
        String prefix = head.substring(0, head.length() - "_helmet".length());
        return item(run.actor.getItemBySlot(EquipmentSlot.CHEST)).equals(prefix + "_chestplate")
                && item(run.actor.getItemBySlot(EquipmentSlot.LEGS)).equals(prefix + "_leggings")
                && item(run.actor.getItemBySlot(EquipmentSlot.FEET)).equals(prefix + "_boots") ? prefix.substring(10) : "";
    }

    static String role(Entity entity) {
        if (entity == null) return "";
        return entity.entityTags().stream().filter(t -> t.startsWith("mw_")).map(t -> t.substring(3)).findFirst().orElse("");
    }

    public static void harvestStart(Player player, BlockPos position, BlockState before, ItemStack tool) {
        Run run = playerRun(player);
        if (run != null) {
            harvest = new Harvest(run, position.immutable(), blockName(before), item(tool), new ArrayList<>(), new ArrayList<>());
        }
    }

    public static void harvestEnd(Player player, BlockPos position) {
        Run run = playerRun(player);
        if (harvest == null || harvest.run != run || !position.equals(harvest.position)) return;
        var captured = harvest;
        harvest = null;
        emit(run, "harvest", Map.of("pos", xyz(position), "block", captured.oldBlock, "tool", captured.tool,
                "drop_ids", captured.ids, "drop_items", captured.items));
    }

    public static void pickup(Player player, ItemEntity itemEntity) {
        Run run = playerRun(player);
        if (run != null) emit(run, "pickup", Map.of("uuid", itemEntity.getStringUUID(), "item", item(itemEntity.getItem()),
                "pos", xyz(itemEntity.position())));
    }

    public static void placed(BlockPlaceContext context, BlockItem item) {
        Run run = playerRun(context.getPlayer());
        if (run != null) {
            BlockPos position = context.getClickedPos();
            emit(run, "place", Map.of("pos", xyz(position), "item", BuiltInRegistries.ITEM.getKey(item).toString(),
                    "block", blockName(run.level.getBlockState(position))));
        }
    }

    public static void crafted(Player player, ItemStack result, int amount) {
        Run run = playerRun(player);
        if (run == null || amount < 1) return;
        var container = run.actor.containerMenu;
        String menu = menuType(container);
        int size = "inventory".equals(menu) ? 4 : 9;
        var grid = new ArrayList<Map<String, Object>>();
        for (int slot = 1; slot <= size; slot++) grid.add(stack(container.getSlot(slot).getItem()));
        emit(run, "craft", Map.of("item", item(result), "amount", amount, "menu", menu, "grid", grid));
    }

    public static ItemStack beforeClick(AbstractContainerMenu menu, Player player, int slot) {
        return playerRun(player) != null && slot >= 0 && slot < menu.slots.size() ? menu.getSlot(slot).getItem().copy() : ItemStack.EMPTY;
    }

    public static void afterClick(AbstractContainerMenu menu, Player player, int slot, ItemStack before) {
        Run run = playerRun(player);
        if (run == null || before.isEmpty()) return;
        var from = menu.getSlot(slot);
        var after = from.getItem();
        if (ItemStack.isSameItemSameComponents(before, after) && after.getCount() >= before.getCount()) return;
        var pos = from.container instanceof BlockEntity container ? container.getBlockPos() : run.lastUse;
        var fields = new LinkedHashMap<String, Object>(stack(before));
        fields.put("slot", slot);
        fields.put("menu", menuType(menu));
        if (pos != null) fields.put("pos", xyz(pos));
        emit(run, "take_slot", fields);
    }

    public static void consumed(LivingEntity actor, ItemStack stack) {
        if (actor instanceof Player player) {
            Run run = playerRun(player);
            if (run != null) emit(run, "consume", stack(stack));
        }
    }

    public static void dropped(Player player, ItemEntity itemEntity) {
        Run run = playerRun(player);
        if (run != null && itemEntity != null) emit(run, "drop", Map.of("uuid", itemEntity.getStringUUID(),
                "item", item(itemEntity.getItem()), "count", itemEntity.getItem().getCount()));
    }

    public static void liquidChanged(Level level, BlockPos position, BlockState before) {
        if (!(level instanceof ServerLevel)) return;
        Run run = CatalogWatcher.active();
        if (run == null || run.level != level) return;
        var after = blockName(level.getBlockState(position));
        if (!blockName(before).equals(after)) emit(run, "fluid_reaction", Map.of("pos", xyz(position),
                "before", blockName(before), "after", after));
    }

    public static void beginShear(Player player, Sheep target, InteractionHand hand) {
        Run run = playerRun(player);
        if (run != null && !target.isSheared() && "minecraft:shears".equals(item(player.getItemInHand(hand)))) {
            shearing = new Shearing(run, target, new ArrayList<>());
        }
    }

    public static void endShear(Player player, Sheep target) {
        Run run = playerRun(player);
        if (shearing == null || shearing.run != run || shearing.target != target) return;
        var current = shearing;
        shearing = null;
        if (target.isSheared() && !current.drops.isEmpty()) {
            emit(run, "shear", Map.of("uuid", target.getStringUUID(), "role", role(target), "drop_ids", current.drops));
        }
    }

    public static void slept(Player player, BlockPos position) {
        Run run = playerRun(player);
        if (run != null && player.isSleeping()) emit(run, "sleep", Map.of("pos", xyz(position),
                "world_time", run.level.getOverworldClockTime() % 24000L, "sleeping", true));
    }

    public static boolean arenaTeleport(LivingEntity target, double x, double y, double z) {
        if (!(target.level() instanceof ServerLevel)) return true;
        Run run = CatalogWatcher.active();
        return run == null || target.level() != run.level || role(target).isEmpty()
                || CatalogWatcher.area(run.definition).contains(x, y, z);
    }

}
