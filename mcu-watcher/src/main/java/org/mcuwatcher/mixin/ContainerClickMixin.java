package org.mcuwatcher.mixin;

import org.mcuwatcher.WatcherEvents;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.inventory.AbstractContainerMenu;
import net.minecraft.world.inventory.ContainerInput;
import net.minecraft.world.item.ItemStack;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(AbstractContainerMenu.class)
abstract class ContainerClickMixin {
    @Unique private ItemStack microeval$before = ItemStack.EMPTY;

    @Inject(method = "clicked", at = @At("HEAD"))
    private void microeval$beforeClick(int slot, int button, ContainerInput action, Player player, CallbackInfo callback) {
        microeval$before = WatcherEvents.beforeClick((AbstractContainerMenu) (Object) this, player, slot);
    }

    @Inject(method = "clicked", at = @At("RETURN"))
    private void microeval$afterClick(int slot, int button, ContainerInput action, Player player, CallbackInfo callback) {
        WatcherEvents.afterClick((AbstractContainerMenu) (Object) this, player, slot, microeval$before);
        microeval$before = ItemStack.EMPTY;
    }
}
