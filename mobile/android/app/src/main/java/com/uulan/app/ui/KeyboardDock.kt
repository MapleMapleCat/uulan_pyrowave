package com.uulan.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.uulan.app.core.UulanNative
import com.uulan.app.input.HeldModifiers
import com.uulan.app.input.Keys
import com.uulan.app.input.PcKey
import com.uulan.app.model.KeyboardTab
import com.uulan.app.model.RemoteCombo
import top.yukonga.miuix.kmp.basic.Text

private data class DockKey(val label: String, val code: Int)

private val WindowsModifiers = listOf(
    DockKey("Ctrl", Keys.CTRL), DockKey("Alt", Keys.ALT), DockKey("Shift", Keys.SHIFT), DockKey("Win", Keys.WIN),
)
private val MacModifiers = listOf(
    DockKey("⌘", Keys.WIN), DockKey("⌥", Keys.ALT), DockKey("⌃", Keys.CTRL), DockKey("⇧", Keys.SHIFT),
)
private val StripKeys = listOf(
    DockKey("Esc", Keys.ESC), DockKey("Tab", Keys.TAB), DockKey("↑", Keys.UP), DockKey("↓", Keys.DOWN),
    DockKey("←", Keys.LEFT), DockKey("→", Keys.RIGHT), DockKey("Del", Keys.DELETE),
)
private val MoreKeys = listOf(
    DockKey("Enter", Keys.ENTER), DockKey("⌫", Keys.BACKSPACE), DockKey("Home", Keys.HOME), DockKey("End", Keys.END),
    DockKey("PgUp", Keys.PAGE_UP), DockKey("PgDn", Keys.PAGE_DOWN),
) + Keys.F.mapIndexed { i, code -> DockKey("F${i + 1}", code) }

/**
 * The keyboard: a bar over the full width with three tabs, 输入法, 快捷键 and 电脑键盘, on top of
 * whichever one is open. (电脑键盘's keys are [PcKeyboardView]'s; what they leave out is in this bar.)
 */
@Composable
fun KeyboardDock(
    hostOs: Int,
    combos: List<RemoteCombo>,
    onCombo: (RemoteCombo) -> Unit,
    pcStrip: List<PcKey>,
    tab: KeyboardTab,
    modifiers: HeldModifiers,
    /** A phone held upright: the keys get a row of their own under the tabs. */
    upright: Boolean,
    shortcutsHeight: Dp,
    onTab: (KeyboardTab) -> Unit,
    onKeyTouched: () -> Unit,
    onClose: () -> Unit,
    modifier: Modifier = Modifier,
) {
    @Composable
    fun Strip(place: Modifier) {
        if (tab == KeyboardTab.Pc) PcStrip(pcStrip, modifiers, onKeyTouched, place) else KeyStrip(hostOs, modifiers, onKeyTouched, place)
    }
    Column(modifier.fillMaxWidth()) {
        Row(
            Modifier.fillMaxWidth().height(44.dp).padding(start = 12.dp, end = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                KeyboardTab.entries.forEach { t ->
                    val on = t == tab
                    Box(
                        Modifier.fillMaxHeight().selectable(on, role = Role.Tab) { onTab(t) },
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            t.title,
                            color = if (on) Color.White else PanelStyle.Secondary,
                            fontSize = 14.sp,
                            fontWeight = if (on) FontWeight.SemiBold else FontWeight.Normal,
                        )
                        if (on) {
                            Box(
                                Modifier.align(Alignment.BottomCenter).padding(bottom = 4.dp)
                                    .size(24.dp, 3.dp).clip(CircleShape).background(PanelStyle.Accent),
                            )
                        }
                    }
                }
            }
            if (upright) {
                Spacer(Modifier.weight(1f))
            } else {
                Strip(Modifier.weight(1f))
            }
            Box(
                Modifier.size(44.dp).clip(CircleShape)
                    .clickable(onClickLabel = "收起键盘", role = Role.Button, onClick = onClose),
                contentAlignment = Alignment.Center,
            ) {
                SessionIcon(SessionIcons.KeyboardDown, Color.White, 22.dp, label = "收起键盘")
            }
        }
        if (upright) Strip(Modifier.height(42.dp).padding(horizontal = 12.dp))
        if (tab == KeyboardTab.Shortcuts) {
            Shortcuts(
                combos.ifEmpty { RemoteCombo.fallbackForHostOs(hostOs) },
                onCombo,
                modifiers,
                onKeyTouched,
                Modifier.height(shortcutsHeight).padding(horizontal = 12.dp),
            )
        }
    }
}

@Composable
private fun KeyStrip(hostOs: Int, modifiers: HeldModifiers, onKeyTouched: () -> Unit, modifier: Modifier) {
    Row(
        modifier.horizontalScroll(rememberScrollState()),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        (if (hostOs == UulanNative.OS_WINDOWS) WindowsModifiers else MacModifiers).forEach { k ->
            val down = k.code in modifiers.held
            KeyCap(k.label, Modifier.widthIn(min = 40.dp), down) {
                onKeyTouched()
                modifiers.toggle(k.code)
            }
        }
        Box(Modifier.width(1.dp).height(18.dp).background(Color(0x33FFFFFF)))
        StripKeys.forEach { k ->
            KeyCap(k.label, Modifier.widthIn(min = 40.dp)) {
                onKeyTouched()
                modifiers.press(k.code)
            }
        }
    }
}

/** What 电脑键盘 has no room for: Esc, F1–F12 and the like. */
@Composable
private fun PcStrip(keys: List<PcKey>, modifiers: HeldModifiers, onKeyTouched: () -> Unit, modifier: Modifier) {
    Row(
        modifier.horizontalScroll(rememberScrollState()),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        keys.forEach { k ->
            KeyCap(k.label, Modifier.widthIn(min = 36.dp)) {
                onKeyTouched()
                modifiers.press(k.code)
            }
        }
    }
}

@Composable
private fun KeyCap(label: String, modifier: Modifier, down: Boolean = false, onClick: () -> Unit) {
    Box(
        modifier
            .height(34.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(if (down) PanelStyle.Accent else PanelStyle.Card)
            .clickable(role = Role.Button, onClick = onClick)
            .padding(horizontal = 8.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(label, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Medium, maxLines = 1)
    }
}

@Composable
private fun Shortcuts(
    combos: List<RemoteCombo>,
    onCombo: (RemoteCombo) -> Unit,
    modifiers: HeldModifiers,
    onKeyTouched: () -> Unit,
    modifier: Modifier,
) {
    Column(
        modifier.verticalScroll(rememberScrollState()).padding(vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        EvenGrid(combos, minWidth = 132.dp, gap = 8.dp) { c, m ->
            Column(
                m.height(46.dp).clip(RoundedCornerShape(10.dp)).background(PanelStyle.Card)
                    .clickable(role = Role.Button) {
                        onKeyTouched()
                        onCombo(c)
                    }
                    .padding(horizontal = 6.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center,
            ) {
                Text(c.label, color = Color.White, fontSize = 13.sp, lineHeight = 17.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(c.keys, color = PanelStyle.Secondary, fontSize = 11.sp, lineHeight = 14.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
        }
        EvenGrid(MoreKeys, minWidth = 52.dp, gap = 6.dp) { k, m ->
            KeyCap(k.label, m) {
                onKeyTouched()
                modifiers.press(k.code)
            }
        }
    }
}

/** As many columns as fit, all the same width. (A lazy grid cannot be inside something that scrolls.) */
@Composable
private fun <T> EvenGrid(items: List<T>, minWidth: Dp, gap: Dp, cell: @Composable (T, Modifier) -> Unit) {
    BoxWithConstraints(Modifier.fillMaxWidth()) {
        val columns = ((maxWidth + gap) / (minWidth + gap)).toInt().coerceAtLeast(1)
        Column(verticalArrangement = Arrangement.spacedBy(gap)) {
            items.chunked(columns).forEach { row ->
                Row(horizontalArrangement = Arrangement.spacedBy(gap)) {
                    row.forEach { cell(it, Modifier.weight(1f)) }
                    repeat(columns - row.size) { Spacer(Modifier.weight(1f)) }
                }
            }
        }
    }
}
