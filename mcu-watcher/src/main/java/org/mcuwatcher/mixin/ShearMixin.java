package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.animal.sheep.Sheep;
import net.minecraft.world.entity.player.Player;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(Sheep.class)
abstract class ShearMixin {
    @Inject(method = "mobInteract", at = @At("HEAD"))
    private void microeval$beforeShear(Player player, InteractionHand hand, CallbackInfoReturnable<InteractionResult> result) {
        WatcherEvents.beginShear(player, (Sheep) (Object) this, hand);
    }

    @Inject(method = "mobInteract", at = @At("RETURN"))
    private void microeval$afterShear(Player player, InteractionHand hand, CallbackInfoReturnable<InteractionResult> result) {
        WatcherEvents.endShear(player, (Sheep) (Object) this);
    }
}
