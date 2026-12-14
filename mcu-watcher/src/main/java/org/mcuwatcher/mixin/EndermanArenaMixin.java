package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.world.entity.monster.Enderman;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(Enderman.class)
abstract class EndermanArenaMixin {
    @Inject(method = "canRandomlyTeleportTo", at = @At("RETURN"), cancellable = true)
    private void microeval$boundTeleport(double x, double y, double z, CallbackInfoReturnable<Boolean> callback) {
        var target = (Enderman) (Object) this;
        if (callback.getReturnValue() && !WatcherEvents.arenaTeleport(target, x, y, z)) {
            callback.setReturnValue(false);
        }
    }
}
