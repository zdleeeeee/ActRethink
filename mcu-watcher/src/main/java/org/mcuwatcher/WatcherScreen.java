package org.mcuwatcher;

import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.network.chat.Component;

final class WatcherScreen extends Screen {
    private static final List<String> FAMILIES = List.of("all", "craft", "make", "combat", "mine", "explore");
    private final CatalogWatcher watcher;
    private List<WatcherModel.Definition> matches = List.of();
    private Button[] rows;
    private Button previous;
    private Button next;
    private Button start;
    private Button stop;
    private EditBox search;
    private int family;
    private int page;
    private String selected = "";

    WatcherScreen(CatalogWatcher watcher) {
        super(Component.translatable("mcuwatcher.title"));
        this.watcher = watcher;
    }

    @Override
    protected void init() {
        int available = Math.max(180, Math.min(386, width - 20));
        int x = (width - available) / 2;
        int categoryWidth = 123;
        search = new EditBox(font, x, 34, available - categoryWidth - 6, 20, Component.translatable("mcuwatcher.search"));
        search.setMaxLength(72);
        search.setHint(Component.translatable("mcuwatcher.search"));
        addRenderableWidget(search);
        button(familyText(), x + available - categoryWidth, 34, categoryWidth, pressed -> {
            family = (family + 1) % FAMILIES.size();
            pressed.setMessage(familyText());
            page = 0;
            filter();
        });
        rows = new Button[Math.max(3, Math.min(7, (height - 127) / 22))];
        for (int index = 0; index < rows.length; index++) {
            final int row = index;
            rows[index] = button(Component.empty(), x, 62 + 22 * row, available, ignored -> {
                selected = matches.get(page * rows.length + row).id();
                updateRows();
            });
        }
        int actions = Math.min(height - 50, 64 + 22 * rows.length);
        previous = button(Component.literal("‹"), x, actions, 26, ignored -> {
            page--;
            updateRows();
        });
        next = button(Component.literal("›"), x + 30, actions, 26, ignored -> {
            page++;
            updateRows();
        });
        start = button(Component.translatable("mcuwatcher.start"), x + available - 145, actions, 72, ignored -> {
            send("start " + selected);
            onClose();
        });
        stop = button(Component.translatable("mcuwatcher.stop"), x + available - 69, actions, 69, ignored -> {
            send("stop");
            onClose();
        });
        button(hudText(), x, height - 25, 100, pressed -> {
            watcher.toggleHud();
            pressed.setMessage(hudText());
        });
        button(Component.translatable("gui.done"), x + available - 80, height - 25, 80, ignored -> onClose());
        search.setResponder(query -> {
            page = 0;
            filter();
        });
        filter();
    }

    private Button button(Component text, int x, int y, int width, Button.OnPress action) {
        return addRenderableWidget(Button.builder(text, action).bounds(x, y, width, 20).build());
    }

    private Component familyText() { return Component.translatable("mcuwatcher.family." + FAMILIES.get(family)); }
    private Component hudText() { return Component.translatable(watcher.settings().hudVisible() ? "mcuwatcher.hud_on" : "mcuwatcher.hud_off"); }

    private void filter() {
        String query = search.getValue().trim().toLowerCase(Locale.ROOT);
        matches = watcher.definitions().values().stream()
                .filter(task -> family == 0 || task.family().equals(FAMILIES.get(family)))
                .filter(task -> (task.id() + " " + task.title()).toLowerCase(Locale.ROOT).contains(query))
                .sorted(Comparator.comparing(WatcherModel.Definition::id)).toList();
        selected = matches.stream().anyMatch(task -> task.id().equals(selected)) ? selected : "";
        updateRows();
    }

    private void updateRows() {
        for (int i = 0; i < rows.length; i++) {
            int offset = page * rows.length + i;
            var button = rows[i];
            button.visible = offset < matches.size();
            if (button.visible) {
                var task = matches.get(offset);
                String label = (task.id().equals(selected) ? "✓  " : "") + task.title() + "  ·  " + task.id();
                button.setMessage(Component.literal(font.plainSubstrByWidth(label, button.getWidth() - 10)));
            }
        }
        previous.active = page > 0;
        next.active = (page + 1) * rows.length < matches.size();
        start.active = !selected.isEmpty() && CatalogWatcher.examEnabled(minecraft.getSingleplayerServer());
        var run = watcher.snapshot();
        stop.active = run != null && "running".equals(run.status());
    }

    private void send(String command) {
        if (minecraft.player != null) minecraft.player.connection.sendCommand("mcu_watch " + command);
    }

    @Override
    public void extractRenderState(GuiGraphicsExtractor graphics, int mouseX, int mouseY, float delta) {
        super.extractRenderState(graphics, mouseX, mouseY, delta);
        graphics.centeredText(font, title, width / 2, 14, 0xfff1f6f5);
        Component help = CatalogWatcher.examEnabled(minecraft.getSingleplayerServer())
                ? Component.translatable("mcuwatcher.result_count", matches.size())
                : Component.translatable("mcuwatcher.enable_hint");
        graphics.centeredText(font, help, width / 2, height - 38, 0xffc3d4d0);
    }

    @Override
    public boolean isPauseScreen() { return false; }
}
