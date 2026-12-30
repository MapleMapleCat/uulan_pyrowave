package com.uulan.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.uulan.app.core.MainUiState
import com.uulan.app.core.SessionEngine
import top.yukonga.miuix.kmp.basic.ButtonDefaults
import top.yukonga.miuix.kmp.basic.Icon
import top.yukonga.miuix.kmp.basic.IconButton
import top.yukonga.miuix.kmp.basic.InfiniteProgressIndicator
import top.yukonga.miuix.kmp.basic.MiuixScrollBehavior
import top.yukonga.miuix.kmp.basic.NavigationBar
import top.yukonga.miuix.kmp.basic.NavigationBarItem
import top.yukonga.miuix.kmp.basic.Scaffold
import top.yukonga.miuix.kmp.basic.Surface
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextButton
import top.yukonga.miuix.kmp.basic.TopAppBar
import top.yukonga.miuix.kmp.icon.MiuixIcons
import top.yukonga.miuix.kmp.icon.symbol.Device
import top.yukonga.miuix.kmp.icon.symbol.Info
import top.yukonga.miuix.kmp.icon.symbol.Refresh
import top.yukonga.miuix.kmp.icon.symbol.Settings
import top.yukonga.miuix.kmp.symbol.rememberSymbolPainter
import top.yukonga.miuix.kmp.symbol.toImageVector
import top.yukonga.miuix.kmp.theme.MiuixTheme

@Composable
fun MainScreen(
    uiState: MainUiState,
    engine: SessionEngine,
) {
    var selectedTab by rememberSaveable { mutableIntStateOf(0) }

    val titles = listOf("设备", "设置", "关于")
    val scrollBehavior = MiuixScrollBehavior()

    val navIcons = listOf(
        MiuixIcons.Symbol.Device.toImageVector(),
        MiuixIcons.Symbol.Settings.toImageVector(),
        MiuixIcons.Symbol.Info.toImageVector(),
    )

    Box(modifier = Modifier.fillMaxSize()) {
        Scaffold(
            topBar = {
                TopAppBar(
                    title = "uulan",
                    largeTitle = titles[selectedTab],
                    scrollBehavior = scrollBehavior,
                    actions = {
                        if (selectedTab == 0) {
                            IconButton(onClick = { engine.refreshDiscovery() }) {
                                Icon(
                                    painter = rememberSymbolPainter(MiuixIcons.Symbol.Refresh),
                                    contentDescription = "重新搜索",
                                    modifier = Modifier.size(22.dp),
                                )
                            }
                        }
                    },
                )
            },
            bottomBar = {
                NavigationBar {
                    titles.forEachIndexed { index, label ->
                        NavigationBarItem(
                            selected = selectedTab == index,
                            onClick = { selectedTab = index },
                            icon = navIcons[index],
                            label = label,
                        )
                    }
                }
            },
        ) { paddingValues ->
            when (selectedTab) {
                0 -> DevicesTab(
                    uiState = uiState,
                    engine = engine,
                    paddingValues = paddingValues,
                    scrollBehavior = scrollBehavior,
                )
                1 -> SettingsTab(
                    uiState = uiState,
                    engine = engine,
                    paddingValues = paddingValues,
                    scrollBehavior = scrollBehavior,
                )
                2 -> AboutTab(
                    uiState = uiState,
                    engine = engine,
                    paddingValues = paddingValues,
                    scrollBehavior = scrollBehavior,
                )
            }
        }

        if (uiState.connecting) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color.Black.copy(alpha = 0.35f))
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {},
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = MiuixTheme.colorScheme.surface,
                ) {
                    Column(
                        modifier = Modifier.padding(horizontal = 28.dp, vertical = 22.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        InfiniteProgressIndicator()
                        Text(
                            text = "正在连接…",
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = MiuixTheme.colorScheme.onSurface,
                        )
                        Spacer(Modifier.height(2.dp))
                        TextButton(
                            text = "取消",
                            colors = ButtonDefaults.textButtonColors(),
                            onClick = { engine.cancelConnecting() },
                        )
                    }
                }
            }
        }
    }
}
