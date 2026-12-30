package com.uulan.app.ui

import android.os.Build
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.uulan.app.BuildConfig
import com.uulan.app.core.MainUiState
import com.uulan.app.core.SessionEngine
import com.uulan.app.core.UpdateUiState
import com.uulan.app.model.TouchMode
import top.yukonga.miuix.kmp.basic.BasicComponent
import top.yukonga.miuix.kmp.basic.Card
import top.yukonga.miuix.kmp.basic.ScrollBehavior
import top.yukonga.miuix.kmp.basic.SmallTitle
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.theme.MiuixTheme
import top.yukonga.miuix.kmp.utils.overScrollVertical

@Composable
fun AboutTab(
    uiState: MainUiState,
    engine: SessionEngine,
    paddingValues: PaddingValues,
    scrollBehavior: ScrollBehavior,
) {
    val layoutDirection = LocalLayoutDirection.current
    val uriHandler = LocalUriHandler.current
    val codecs = uiState.codecSummary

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
        item(key = "app_info") {
            AboutCenteredGroup {
                SmallTitle(text = "uulan")
                Card(modifier = Modifier.fillMaxWidth()) {
                    BasicComponent(
                        title = "版本",
                        summary = "${BuildConfig.VERSION_NAME} · 协议 v2",
                    )
                    BasicComponent(
                        title = "文件保存位置",
                        summary = engine.downloadDirPath(),
                    )
                }
                Spacer(Modifier.height(8.dp))
            }
        }

        item(key = "update") {
            val update = uiState.update
            AboutCenteredGroup {
                SmallTitle(text = "更新")
                Card(modifier = Modifier.fillMaxWidth()) {
                    BasicComponent(
                        title = if (update.checking) "正在检查更新…" else "检查更新",
                        summary = updateStatus(update),
                        onClick = { engine.checkUpdates(force = true) },
                    )
                    update.found?.let { found ->
                        BasicComponent(
                            title = "前往下载 ${found.label}",
                            summary = (found.notes.map { "· $it" } +
                                "下载 ${found.asset} 直接安装，设置和连过的电脑都会保留")
                                .joinToString("\n"),
                            onClick = { runCatching { uriHandler.openUri(found.url) } },
                        )
                    }
                }
                Text(
                    text = "最多 12 小时到 GitHub 查一次，不发送本机的任何信息",
                    fontSize = 12.sp,
                    color = MiuixTheme.colorScheme.onSurfaceVariantSummary,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                )
            }
        }

        item(key = "gestures_guide") {
            AboutCenteredGroup {
                SmallTitle(text = "手势")
                Card(modifier = Modifier.fillMaxWidth()) {
                    BasicComponent(
                        title = TouchMode.Trackpad.label,
                        summary = "单指拖动：移动指针\n轻点：左键\n双指轻点：右键\n三指轻点：中键\n长按后拖动：按住左键拖\n双指滑动：滚动，放大后是平移画面\n双指捏合：缩放画面",
                    )
                    BasicComponent(
                        title = TouchMode.Direct.label,
                        summary = "轻点：左键\n长按：右键\n单指拖动：按住左键拖，放大后是平移画面\n双指滑动：滚动\n双指捏合：缩放画面",
                    )
                }
                Spacer(Modifier.height(8.dp))
            }
        }

        item(key = "codec_caps") {
            AboutCenteredGroup {
                SmallTitle(text = "这台设备的解码")
                Card(modifier = Modifier.fillMaxWidth()) {
                    BasicComponent(
                        title = "型号",
                        summary = "${Build.MANUFACTURER} ${Build.MODEL} · Android ${Build.VERSION.RELEASE}",
                    )
                    BasicComponent(
                        title = "H.264",
                        summary = codecs?.h264Decoder?.let { "$it\n${codecs.h264MaxRealTime}" } ?: "不支持",
                    )
                    BasicComponent(
                        title = "HEVC",
                        summary = codecs?.hevcDecoder?.let {
                            "$it\n${codecs.hevcMaxRealTime} · 4:4:4 ${if (codecs.hevc444Available) "支持" else "不支持"}"
                        } ?: "不支持",
                    )
                }
            }
        }
    }
}

private fun updateStatus(u: UpdateUiState): String {
    val found = u.found
    return when {
        u.checking -> "正在连接 GitHub…"
        found != null -> buildString {
            append("有新版本 ${found.label}")
            if (found.date.isNotEmpty()) append("（${found.date} 发布）")
            if (found.version == u.skipped) append("，已跳过")
        }
        u.error != null -> "检查失败：${u.error}"
        u.checkedAt != 0L -> "已是最新版本（" +
            SimpleDateFormat("M 月 d 日 HH:mm", Locale.CHINA).format(Date(u.checkedAt)) + " 检查）"
        else -> "还没检查过，轻触检查"
    }
}

@Composable
private fun AboutCenteredGroup(content: @Composable () -> Unit) {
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
