package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerPlayer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(ServerPlayer.class)
abstract class SleepMixin {
    @Inject(method = "startSleeping", at = @At("RETURN"))
    private void microeval$didSleep(BlockPos pos, CallbackInfoReturnable<Boolean> result) {
        if (result.getReturnValue()) WatcherEvents.slept((ServerPlayer) (Object) this, pos);
    }
}
