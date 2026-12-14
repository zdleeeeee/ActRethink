package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.player.Player;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ItemEntity.class)
abstract class PickupMixin {
    @Inject(method = "playerTouch", at = @At(value = "INVOKE", target =
            "Lnet/minecraft/world/entity/player/Player;onItemPickup(Lnet/minecraft/world/entity/item/ItemEntity;)V"))
    private void microeval$pickedUp(Player player, CallbackInfo callback) {
        WatcherEvents.pickup(player, (ItemEntity) (Object) this);
    }
}
