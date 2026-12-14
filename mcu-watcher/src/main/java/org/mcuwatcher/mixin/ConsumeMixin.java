package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(ItemStack.class)
abstract class ConsumeMixin {
    @Inject(method = "finishUsingItem", at = @At("HEAD"))
    private void microeval$consume(Level level, LivingEntity user, CallbackInfoReturnable<ItemStack> result) {
        WatcherEvents.consumed(user, (ItemStack) (Object) this);
    }
}
