package com.uulan.app.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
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
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.uulan.app.core.MainUiState
import com.uulan.app.core.SessionEngine
import com.uulan.app.model.Appearance
import com.uulan.app.model.CodecPref
import com.uulan.app.model.FPS_CHOICES
import com.uulan.app.model.Quality
import com.uulan.app.model.Resolution
import com.uulan.app.model.ToolbarHiding
import com.uulan.app.model.TouchMode
import top.yukonga.miuix.kmp.basic.BasicComponent
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.ScrollBehavior
import top.yukonga.miuix.kmp.basic.Slider
import top.yukonga.miuix.kmp.basic.SmallTitle
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.preference.SwitchPreference
import top.yukonga.miuix.kmp.preference.WindowDropdownPreference
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.utils.overScrollVertical
import kotlin.math.roundToInt

@Composable
fun SettingsTab(
    uiState: MainUiState,
    engine: SessionEngine,
    paddingValues: PaddingValues,
    scrollBehavior: ScrollBehavior,
) {
    val layoutDirection = LocalLayoutDirection.current
    val settings = uiState.config.settings
    val mobile = uiState.mobilePrefs
    val appearance = uiState.config.ui.appearance
    val privacyImagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent(),
    ) { uri ->
        if (uri != null) engine.setPrivacyImageFromUri(uri)
    }

    val startInset = paddingValues.calculateStartPadding(layoutDirection)
    val endInset = paddingValues.calculateEndPadding(layoutDirection)
    val topInset = paddingValues.calculateTopPadding()
    val bottomInset = paddingValues.calculateBottomPadding()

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
        item(key = "video_quality") {
            SettingsCenteredGroup {
                SmallTitle(text = "画质与编码")
                Card(modifier = Modifier.fillMaxWidth()) {
                    WindowDropdownPreference(
                        title = "帧率",
                        items = FPS_CHOICES.map { "$it fps" },
                        selectedIndex = FPS_CHOICES.indexOf(settings.fps).coerceAtLeast(0),
                        onSelectedIndexChange = { idx ->
                            engine.updateSettings { it.copy(fps = FPS_CHOICES[idx]) }
                        },
                    )
                    WindowDropdownPreference(
                        title = "画质",
                        items = Quality.entries.map { it.label },
                        selectedIndex = Quality.entries.indexOf(settings.quality).coerceAtLeast(0),
                        onSelectedIndexChange = { idx ->
                            engine.updateSettings { it.copy(quality = Quality.entries[idx]) }
                        },
                    )
                    if (settings.quality == Quality.Custom) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 16.dp, vertical = 12.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                            ) {
                                Text(
                                    text = "自定义码率",
                                    fontSize = 15.sp,
                                    fontWeight = FontWeight.Medium,
                                    color = MiuixTheme.colorScheme.onSurface,
                                )
                                Text(
                                    text = "${settings.customMbps} Mbit/s",
                                    fontSize = 14.sp,
                                    color = MiuixTheme.colorScheme.primary,
                                )
                            }
                            Spacer(Modifier.height(8.dp))
                            Slider(
                                value = ((settings.customMbps - 2f) / 398f).coerceIn(0f, 1f),
                                onValueChange = { frac ->
                                    val mbps = (2f + frac * 398f).roundToInt().coerceIn(2, 400)
                                    engine.updateSettings { it.copy(customMbps = mbps) }
                                },
                            )
                        }
                    }
                    val hevcAvailable = uiState.codecSummary?.hevcAvailable != false
                    val codecItems = CodecPref.entries.map { c ->
                        if (c == CodecPref.Hevc && !hevcAvailable) "${c.label}（这台设备不能解码）" else c.label
                    }
                    val effectiveCodecIdx = if (!hevcAvailable && settings.codec == CodecPref.Hevc) {
                        0
                    } else {
                        CodecPref.entries.indexOf(settings.codec).coerceAtLeast(0)
                    }
                    WindowDropdownPreference(
                        title = "编码",
                        summary = if (hevcAvailable) null else "这台设备不能解码 HEVC，用 H.264",
                        items = codecItems,
                        selectedIndex = effectiveCodecIdx,
                        onSelectedIndexChange = { idx ->
                            val picked = CodecPref.entries[idx]
                            if (picked == CodecPref.Hevc && !hevcAvailable) return@WindowDropdownPreference
                            engine.updateSettings { it.copy(codec = picked) }
                        },
                    )
                    val hevc444Supported = uiState.codecSummary?.hevc444Available == true
                    val allow444 = hevc444Supported && settings.codec != CodecPref.H264
                    SwitchPreference(
                        title = "4:4:4 清晰文字（办公/代码）",
                        summary = when {
                            !hevc444Supported -> "这台设备不能解码"
                            settings.codec == CodecPref.H264 -> "需要 HEVC，现在选的是 H.264"
                            else -> "小字和彩色文字更清楚，要对方显卡支持"
                        },
                        checked = allow444 && settings.chroma444,
                        enabled = allow444,
                        onCheckedChange = { on ->
                            if (allow444) {
                                engine.updateSettings { it.copy(chroma444 = on) }
                            }
                        },
                    )
                    WindowDropdownPreference(
                        title = "传输分辨率上限",
                        summary = "对方编码 4K 太慢、帧率上不去时再限制",
                        items = Resolution.entries.map { it.label },
                        selectedIndex = Resolution.entries.indexOf(settings.maxResolution).coerceAtLeast(0),
                        onSelectedIndexChange = { idx ->
                            engine.updateSettings { it.copy(maxResolution = Resolution.entries[idx]) }
                        },
                    )
                }
                Spacer(Modifier.height(8.dp))
            }
        }

        item(key = "audio_clipboard") {
            SettingsCenteredGroup {
                SmallTitle(text = "会话")
                Card(modifier = Modifier.fillMaxWidth()) {
                    SwitchPreference(
                        title = "声音",
                        summary = "播放对方电脑的声音",
                        checked = settings.audio,
                        onCheckedChange = { on ->
                            engine.updateSettings { it.copy(audio = on) }
                        },
                    )
                    SwitchPreference(
                        title = "剪贴板同步",
                        summary = "两边复制的文字和文件自动同步",
                        checked = settings.clipboard,
                        onCheckedChange = { on ->
                            engine.updateSettings { it.copy(clipboard = on) }
                        },
                    )
                    SwitchPreference(
                        title = "光标画进视频",
                        summary = "显示对方画面里的鼠标指针；关着时用本机的，手感更快",
                        checked = settings.cursorInVideo,
                        onCheckedChange = { on ->
                            engine.updateSettings { it.copy(cursorInVideo = on) }
                        },
                    )
                    SwitchPreference(
                        title = "Ctrl 与 ⌘ 互换",
                        summary = "接了实体键盘时用",
                        checked = settings.swapCtrlCmd,
                        onCheckedChange = { on ->
                            engine.updateSettings { it.copy(swapCtrlCmd = on) }
                        },
                    )
                }
                Spacer(Modifier.height(8.dp))
            }
        }

        item(key = "touch_control") {
            SettingsCenteredGroup {
                SmallTitle(text = "触摸")
                Card(modifier = Modifier.fillMaxWidth()) {
                    WindowDropdownPreference(
                        title = "触控方式",
                        summary = mobile.touchMode.note,
                        items = TouchMode.entries.map { it.label },
                        selectedIndex = TouchMode.entries.indexOf(mobile.touchMode).coerceAtLeast(0),
                        onSelectedIndexChange = { idx ->
                            engine.updateMobilePrefs { it.copy(touchMode = TouchMode.entries[idx]) }
                        },
                    )
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 12.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = "指针速度",
                                fontSize = 15.sp,
                                fontWeight = FontWeight.Medium,
                                color = MiuixTheme.colorScheme.onSurface,
                            )
                            Text(
                                text = "${String.format("%.2f", mobile.sensitivity)}×",
                                fontSize = 14.sp,
                                color = MiuixTheme.colorScheme.primary,
                            )
                        }
                        Spacer(Modifier.height(8.dp))
                        Slider(
                            value = ((mobile.sensitivity - 0.25f) / 2.25f).coerceIn(0f, 1f),
                            onValueChange = { frac ->
                                val sens = (0.25f + frac * 2.25f).coerceIn(0.25f, 2.5f)
                                val snapped = (sens * 20f).roundToInt() / 20f
                                engine.updateMobilePrefs { it.copy(sensitivity = snapped) }
                            },
                        )
                    }
                    SwitchPreference(
                        title = "显示鼠标按键",
                        summary = "触控方式是「鼠标指针」时，画面上有左键、右键、中键和滚轮",
                        checked = mobile.showMouseButtons,
                        onCheckedChange = { on ->
                            engine.updateMobilePrefs { it.copy(showMouseButtons = on) }
                        },
                    )
                    WindowDropdownPreference(
                        title = "自动隐藏工具栏",
                        summary = "收起后屏幕边上留一个小标签，点它就回来",
                        items = ToolbarHiding.entries.map { it.label },
                        selectedIndex = ToolbarHiding.entries.indexOf(mobile.toolbarHiding).coerceAtLeast(0),
                        onSelectedIndexChange = { idx ->
                            engine.updateMobilePrefs { it.copy(toolbarHiding = ToolbarHiding.entries[idx]) }
                        },
                    )
                    SwitchPreference(
                        title = "自然滚动",
                        summary = "双指滑动时，画面跟着手指走",
                        checked = mobile.naturalScroll,
                        onCheckedChange = { on ->
                            engine.updateMobilePrefs { it.copy(naturalScroll = on) }
                        },
                    )
                    SwitchPreference(
                        title = "震动反馈",
                        checked = mobile.hapticFeedback,
                        onCheckedChange = { on ->
                            engine.updateMobilePrefs { it.copy(hapticFeedback = on) }
                        },
                    )
                    SwitchPreference(
                        title = "保持屏幕常亮",
                        checked = mobile.keepScreenOn,
                        onCheckedChange = { on ->
                            engine.updateMobilePrefs { it.copy(keepScreenOn = on) }
                        },
                    )
                }
                Spacer(Modifier.height(8.dp))
            }
        }

        item(key = "appearance_section") {
            SettingsCenteredGroup {
                SmallTitle(text = "外观")
                Card(modifier = Modifier.fillMaxWidth()) {
                    WindowDropdownPreference(
                        title = "主题",
                        items = Appearance.entries.map { it.label },
                        selectedIndex = Appearance.entries.indexOf(appearance).coerceAtLeast(0),
                        onSelectedIndexChange = { idx ->
                            engine.updateUiConfig { it.copy(appearance = Appearance.entries[idx]) }
                        },
                    )
                    SwitchPreference(
                        title = "显示统计",
                        checked = settings.showStats,
                        onCheckedChange = { on ->
                            engine.updateSettings { it.copy(showStats = on) }
                        },
                    )
                    BasicComponent(
                        title = "隐私屏图片",
                        summary = if (uiState.hasPrivacyImage) {
                            "开启隐私屏时，对方屏幕显示你选的图片"
                        } else {
                            "开启隐私屏时，对方屏幕显示黑屏。点这里选图片"
                        },
                        onClick = {
                            engine.clearPrivacyImageMessage()
                            privacyImagePicker.launch("image/*")
                        },
                    )
                    if (uiState.hasPrivacyImage) {
                        BasicComponent(
                            title = "恢复黑屏",
                            onClick = { engine.clearPrivacyImage() },
                        )
                    }
                    uiState.privacyImageMessage?.let { msg ->
                        Text(
                            text = msg,
                            fontSize = 12.sp,
                            color = MiuixTheme.colorScheme.error,
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun SettingsCenteredGroup(content: @Composable () -> Unit) {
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
