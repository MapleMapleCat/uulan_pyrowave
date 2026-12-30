package com.uulan.app.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.calculateEndPadding
import androidx.compose.foundation.layout.calculateStartPadding
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.uulan.app.BuildConfig
import com.uulan.app.core.AppUpdate
import com.uulan.app.core.MainUiState
import com.uulan.app.core.SessionEngine
import com.uulan.app.core.UulanNative
import com.uulan.app.model.ConnectionPreset
import com.uulan.app.model.DisplayInfo
import com.uulan.app.model.EndpointParseResult
import com.uulan.app.model.KnownDevice
import com.uulan.app.model.SecondScreenLabels
import com.uulan.app.model.SecondScreenState
import com.uulan.app.model.StreamSettings
import top.yukonga.miuix.kmp.basic.ButtonDefaults
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.CardDefaults
import top.yukonga.miuix.kmp.basic.IconButton
import top.yukonga.miuix.kmp.basic.PullToRefresh
import top.yukonga.miuix.kmp.basic.ScrollBehavior
import top.yukonga.miuix.kmp.basic.SmallTitle
import top.yukonga.miuix.kmp.basic.Surface
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextButton
import top.yukonga.miuix.kmp.basic.TextField
import top.yukonga.miuix.kmp.basic.rememberPullToRefreshState
import top.yukonga.miuix.kmp.preference.CheckboxPreference
import top.yukonga.miuix.kmp.preference.WindowDropdownPreference
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.utils.overScrollVertical
import top.yukonga.miuix.kmp.window.WindowDialog

@Composable
fun DevicesTab(
    uiState: MainUiState,
    engine: SessionEngine,
    paddingValues: PaddingValues,
    scrollBehavior: ScrollBehavior,
) {
    val layoutDirection = LocalLayoutDirection.current
    val uriHandler = LocalUriHandler.current
    val pullState = rememberPullToRefreshState()
    var target by remember { mutableStateOf<KnownDevice?>(null) }
    var typingIp by remember { mutableStateOf(false) }
    var showWhere by remember { mutableStateOf(false) }
    val prefs = uiState.mobilePrefs

    val hevc444Available = uiState.codecSummary?.hevc444Available == true
    val activePreset = ConnectionPreset.matching(uiState.config.settings, hevc444Available)

    val startInset = paddingValues.calculateStartPadding(layoutDirection)
    val endInset = paddingValues.calculateEndPadding(layoutDirection)
    val topInset = paddingValues.calculateTopPadding()
    val bottomInset = paddingValues.calculateBottomPadding()

    PullToRefresh(
        isRefreshing = uiState.discovering,
        onRefresh = { engine.refreshDiscovery() },
        pullToRefreshState = pullState,
        contentPadding = PaddingValues(top = topInset),
        topAppBarScrollBehavior = scrollBehavior,
    ) {
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .nestedScroll(scrollBehavior.nestedScrollConnection)
                .overScrollVertical(),
            overscrollEffect = null,
            contentPadding = PaddingValues(
                top = topInset + 8.dp,
                bottom = bottomInset + 20.dp,
                start = startInset + 12.dp,
                end = endInset + 12.dp,
            ),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            uiState.update.banner?.let { update ->
                item(key = "update_banner") {
                    CenteredColumn {
                        UpdateBanner(
                            update = update,
                            onOpen = { runCatching { uriHandler.openUri(update.url) } },
                            onSkip = { engine.skipUpdate() },
                            onLater = { engine.dismissUpdate() },
                        )
                    }
                }
            }

            if (!uiState.connectError.isNullOrBlank()) {
                item(key = "error_banner") {
                    CenteredColumn {
                        Card(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(bottom = 12.dp),
                            colors = CardDefaults.defaultColors(
                                color = MiuixTheme.colorScheme.errorContainer,
                            ),
                            insideMargin = PaddingValues(14.dp),
                            onClick = { engine.clearConnectError() },
                        ) {
                            Text(
                                text = uiState.connectError,
                                color = MiuixTheme.colorScheme.onErrorContainer,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.Medium,
                            )
                            Spacer(Modifier.height(4.dp))
                            Text(
                                text = "轻触关闭提示",
                                color = MiuixTheme.colorScheme.onErrorContainer.copy(alpha = 0.75f),
                                fontSize = 12.sp,
                            )
                        }
                    }
                }
            }

            item(key = "lan") {
                CenteredColumn {
                    AreaHeader(SessionIcons.Wifi, "局域网", "输入 IP") { typingIp = true }
                    Card(modifier = Modifier.fillMaxWidth()) {
                        val here = uiState.devices.filter { !it.far && (uiState.onLan || it.found != null) }
                        here.forEach { DeviceItem(it, it === here.first(), uiState.looked, prefs.screenOf) { target = it } }
                        if (here.isEmpty()) {
                            val text = when {
                                !uiState.looked -> "正在找…"
                                !uiState.onLan -> "没连 Wi-Fi"
                                else -> "没有搜到电脑，对方要开着 uulan"
                            }
                            Text(
                                text,
                                fontSize = 15.sp,
                                color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
                                modifier = Modifier.padding(18.dp),
                            )
                        }
                    }
                    Spacer(Modifier.height(12.dp))
                }
            }

            item(key = "internet") {
                CenteredColumn {
                    val away = uiState.devices.filter { it.far }
                    AreaHeader(SessionIcons.Globe, "外网", if (away.isEmpty()) null else "设备码在哪") { showWhere = !showWhere }
                    Card(modifier = Modifier.fillMaxWidth()) {
                        CodeField(UulanNative::deviceCode) { target = engine.deviceAt(it) }
                        if (away.isEmpty() || showWhere) WhereTheCodeIs()
                        away.forEach { DeviceItem(it, false, uiState.looked, prefs.screenOf) { target = it } }
                    }
                    Spacer(Modifier.height(4.dp))
                }
            }

            item(key = "presets") {
                CenteredColumn {
                    SmallTitle(text = "连接预设")
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Row(
                            modifier = Modifier.horizontalScroll(rememberScrollState()).padding(12.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            ConnectionPreset.ALL.forEach { preset ->
                                PresetChip(
                                    title = if (preset.chroma444 && !hevc444Available) "原画 90fps" else preset.name,
                                    selected = activePreset?.id == preset.id,
                                    onClick = {
                                        engine.updateSettings { cur ->
                                            cur.copy(
                                                fps = preset.fps,
                                                quality = preset.quality,
                                                codec = preset.codec,
                                                chroma444 = if (hevc444Available) preset.chroma444 else false,
                                            )
                                        }
                                    },
                                )
                            }
                        }
                    }
                }
            }
        }
    }

    if (typingIp) {
        IpDialog(
            parse = engine::parseTarget,
            onDismiss = { typingIp = false },
            onAddress = {
                typingIp = false
                target = engine.deviceAt(it)
            },
        )
    }

    target?.let { device ->
        ConnectDialog(
            device = device,
            labels = engine.secondScreenLabels,
            wasScreen = device.wasScreen(prefs.screenOf),
            onDismiss = { target = null },
            onForget = {
                target = null
                engine.forget(device)
            },
            onConnect = { password, rememberPwd, display, asScreen ->
                target = null
                val native = display?.let { it.width to it.height } ?: device.found?.primaryDisplaySize
                engine.connectEndpoint(
                    rawAddr = device.endpoint,
                    password = password,
                    rememberPassword = rememberPwd,
                    hostNameHint = device.name,
                    displayId = display?.id ?: device.saved.firstOrNull()?.displayId,
                    nativeWidth = native?.first ?: 0,
                    nativeHeight = native?.second ?: 0,
                    presetSettings = applyPresetToSettings(uiState.config.settings, activePreset, hevc444Available),
                    secondScreen = if (asScreen) SecondScreenState(portrait = prefs.screenPortrait) else null,
                )
            },
        )
    }
}

private fun KnownDevice.wasScreen(screenOf: Set<String>): Boolean =
    "$addr:$port" in screenOf || saved.any { "${it.addr}:${it.port}" in screenOf }

@Composable
private fun DeviceItem(device: KnownDevice, first: Boolean, looked: Boolean, screenOf: Set<String>, onClick: () -> Unit) {
    val missing = !device.far && device.found == null && looked
    val where = when {
        missing -> "没有搜到"
        !device.far -> device.found?.primaryDisplaySize?.let { "${it.first}×${it.second}" }
        device.code.isNotEmpty() -> device.code
        else -> device.found?.let { device.endpoint }
    }
    DeviceRow(
        title = device.title,
        sub = listOfNotNull(device.osLabel.ifEmpty { null }, where).joinToString(" · "),
        tag = "外网也能连".takeIf { device.door && !device.far },
        go = if (device.wasScreen(screenOf)) "当副屏" else "连接",
        faint = missing,
        first = first,
        onClick = onClick,
    )
}

/** 有新版本时设备页顶上的提示：去 GitHub 发布页下 APK，直接安装覆盖。 */
@Composable
private fun UpdateBanner(
    update: AppUpdate,
    onOpen: () -> Unit,
    onSkip: () -> Unit,
    onLater: () -> Unit,
) {
    val dim = MiuixTheme.colorScheme.onSurfaceVariantSummary
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .padding(bottom = 12.dp),
        insideMargin = PaddingValues(14.dp),
    ) {
        Text(
            text = if (update.nightly) "有新的测试版（${update.version}）" else "uulan 有新版本 ${update.version}",
            color = MiuixTheme.colorScheme.primary,
            fontSize = 16.sp,
            fontWeight = FontWeight.Medium,
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = buildString {
                append("当前是 ${BuildConfig.VERSION_NAME}")
                if (update.date.isNotEmpty()) append("，新版 ${update.date} 发布")
                append("。下载 ${update.asset} 直接安装，设置和连过的电脑都会保留。")
            },
            color = dim,
            fontSize = 13.sp,
        )
        Spacer(Modifier.height(10.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            TextButton(
                text = "稍后",
                onClick = onLater,
                modifier = Modifier.weight(1f),
            )
            TextButton(
                text = "前往下载",
                colors = ButtonDefaults.textButtonColorsPrimary(),
                onClick = onOpen,
                modifier = Modifier.weight(1f),
            )
        }
        Text(
            text = "跳过这个版本",
            color = dim,
            fontSize = 13.sp,
            modifier = Modifier
                .align(Alignment.CenterHorizontally)
                .clip(RoundedCornerShape(8.dp))
                .clickable(onClick = onSkip)
                .padding(horizontal = 12.dp, vertical = 8.dp),
        )
    }
}

@Composable
private fun CenteredColumn(content: @Composable () -> Unit) {
    Box(
        modifier = Modifier.fillMaxWidth(),
        contentAlignment = Alignment.TopCenter,
    ) {
        Column(
            modifier = Modifier
                .widthIn(max = 720.dp)
                .fillMaxWidth(),
        ) {
            content()
        }
    }
}

@Composable
private fun PresetChip(
    title: String,
    selected: Boolean,
    onClick: () -> Unit,
) {
    Surface(
        modifier = Modifier.clip(RoundedCornerShape(10.dp)),
        shape = RoundedCornerShape(10.dp),
        color = if (selected) MiuixTheme.colorScheme.primaryContainer else MiuixTheme.colorScheme.secondaryContainer,
        onClick = onClick,
    ) {
        Text(
            text = title,
            fontSize = 13.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
            color = if (selected) MiuixTheme.colorScheme.onPrimaryContainer else MiuixTheme.colorScheme.onSecondaryContainer,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
        )
    }
}

/** The computer that was picked: what to do with it, and its password. */
@Composable
private fun ConnectDialog(
    device: KnownDevice,
    labels: SecondScreenLabels,
    wasScreen: Boolean,
    onDismiss: () -> Unit,
    onForget: () -> Unit,
    onConnect: (password: String, remember: Boolean, display: DisplayInfo?, asScreen: Boolean) -> Unit,
) {
    val unavailable = noSecondScreen(device.found?.secondScreen.orEmpty())
    val saved = device.saved.firstOrNull()
    var asScreen by remember(device) { mutableStateOf(wasScreen && unavailable == null) }
    var password by remember(device) { mutableStateOf(saved?.password.orEmpty()) }
    var rememberPwd by remember(device) { mutableStateOf(true) }
    var showPwd by remember { mutableStateOf(false) }
    val displays = device.found?.displays.orEmpty()
    var picked by remember(device) {
        val byId = displays.indexOfFirst { it.id == saved?.displayId }
        mutableStateOf(if (byId >= 0) byId else displays.indexOfFirst { it.main }.coerceAtLeast(0))
    }

    WindowDialog(title = device.title, show = true, onDismissRequest = onDismiss) {
        Column(modifier = Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            val at = when {
                !device.far -> device.endpoint
                else -> device.code.ifEmpty { if (device.found == null) "" else device.endpoint }
            }
            Row(
                Modifier.align(Alignment.CenterHorizontally),
                Arrangement.spacedBy(6.dp),
                Alignment.CenterVertically,
            ) {
                SessionIcon(if (device.far) SessionIcons.Globe else SessionIcons.Wifi, MiuixTheme.colorScheme.primary, 17.dp)
                Text(
                    listOf(if (device.far) "外网" else "局域网", if (at == device.title) "" else at).filter { it.isNotEmpty() }.joinToString(" · "),
                    fontSize = 14.5.sp,
                    color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
                )
            }
            UseChoice(asScreen, labels, unavailable) { asScreen = it }
            if (displays.size > 1 && !asScreen) {
                WindowDropdownPreference(
                    title = "显示器",
                    items = displays.mapIndexed { i, d -> "${d.displayLabel(i)} · ${d.width}×${d.height}" + if (d.main) "（主）" else "" },
                    selectedIndex = picked.coerceIn(0, displays.lastIndex),
                    onSelectedIndexChange = { picked = it },
                )
            }
            TextField(
                value = password,
                onValueChange = { password = it },
                label = "密码",
                useLabelAsPlaceholder = true,
                singleLine = true,
                visualTransformation = if (showPwd) VisualTransformation.None else PasswordVisualTransformation(),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                trailingIcon = {
                    IconButton(onClick = { showPwd = !showPwd }) {
                        SessionIcon(SessionIcons.Eye, MiuixTheme.colorScheme.onSurfaceVariantSummary, 23.dp, label = if (showPwd) "隐藏密码" else "显示密码")
                    }
                },
                modifier = Modifier.fillMaxWidth(),
            )
            CheckboxPreference(title = "记住密码", checked = rememberPwd, onCheckedChange = { rememberPwd = it })
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                TextButton(text = "取消", onClick = onDismiss, modifier = Modifier.weight(1f))
                TextButton(
                    text = if (asScreen) "开始当副屏" else "连接",
                    enabled = password.isNotEmpty(),
                    colors = ButtonDefaults.textButtonColorsPrimary(),
                    onClick = { onConnect(password, rememberPwd, displays.getOrNull(picked), asScreen) },
                    modifier = Modifier.weight(1f),
                )
            }
            if (device.saved.isNotEmpty()) {
                Text(
                    "忘掉这台电脑",
                    fontSize = 14.5.sp,
                    color = MiuixTheme.colorScheme.error,
                    modifier = Modifier
                        .align(Alignment.CenterHorizontally)
                        .clip(RoundedCornerShape(10.dp))
                        .clickable(onClick = onForget)
                        .padding(horizontal = 16.dp, vertical = 10.dp),
                )
            }
        }
    }
}

/** For a computer that the search doesn't come to. (A 设备码 with its own server can be typed here, too.) */
@Composable
private fun IpDialog(parse: (String) -> EndpointParseResult?, onDismiss: () -> Unit, onAddress: (String) -> Unit) {
    var address by remember { mutableStateOf("") }
    val ready = parse(address) != null
    WindowDialog(title = "输入 IP", show = true, onDismissRequest = onDismiss) {
        Column(verticalArrangement = Arrangement.spacedBy(16.dp)) {
            TextField(
                value = address,
                onValueChange = { address = it },
                label = "例如 192.168.1.20",
                useLabelAsPlaceholder = true,
                singleLine = true,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri, imeAction = ImeAction.Go),
                keyboardActions = KeyboardActions(onGo = { if (ready) onAddress(address) }),
                modifier = Modifier.fillMaxWidth(),
            )
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                TextButton(text = "取消", onClick = onDismiss, modifier = Modifier.weight(1f))
                TextButton(
                    text = "下一步",
                    enabled = ready,
                    colors = ButtonDefaults.textButtonColorsPrimary(),
                    onClick = { onAddress(address) },
                    modifier = Modifier.weight(1f),
                )
            }
        }
    }
}

private fun applyPresetToSettings(
    base: StreamSettings,
    preset: ConnectionPreset?,
    hevc444Available: Boolean,
): StreamSettings {
    if (preset == null) return base
    return base.copy(
        fps = preset.fps,
        quality = preset.quality,
        codec = preset.codec,
        chroma444 = hevc444Available && preset.chroma444,
    )
}
