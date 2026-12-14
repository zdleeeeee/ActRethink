package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Block.class)
abstract class OreDropMixin {
    @Inject(method = "playerDestroy", at = @At("HEAD"))
    private void microeval$begin(ServerLevel level, ServerPlayer player, BlockPos position, BlockState state,
                                 BlockEntity blockEntity, ItemStack tool, CallbackInfo callback) {
        WatcherEvents.harvestStart(player, position, state, tool);
    }

    @Inject(method = "playerDestroy", at = @At("RETURN"))
    private void microeval$end(ServerLevel level, ServerPlayer player, BlockPos position, BlockState state,
                               BlockEntity blockEntity, ItemStack tool, CallbackInfo callback) {
        WatcherEvents.harvestEnd(player, position);
    }
}
