package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.context.BlockPlaceContext;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(BlockItem.class)
abstract class DirtPlaceMixin {
    @Inject(method = "place", at = @At("RETURN"))
    private void microeval$placed(BlockPlaceContext context, CallbackInfoReturnable<InteractionResult> callback) {
        if (callback.getReturnValue().consumesAction()) {
            var item = (BlockItem) (Object) this;
            WatcherEvents.placed(context, item);
        }
    }
}
