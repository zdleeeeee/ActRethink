package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.LiquidBlock;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(LiquidBlock.class)
abstract class LiquidReactionMixin {
    @Inject(method = "shouldSpreadLiquid", at = @At("RETURN"))
    private void microeval$react(Level level, BlockPos position, BlockState previous, CallbackInfoReturnable<Boolean> result) {
        WatcherEvents.liquidChanged(level, position, previous);
    }
}
