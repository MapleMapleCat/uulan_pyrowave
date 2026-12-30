package com.uulan.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.OffsetMapping
import androidx.compose.ui.text.input.TransformedText
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import top.yukonga.miuix.kmp.basic.HorizontalDivider
import top.yukonga.miuix.kmp.basic.Text
import top.yukonga.miuix.kmp.basic.TextField
import top.yukonga.miuix.kmp.theme.MiuixTheme

/** 局域网 / 外网: what each of the two areas of 设备页 begins with. */
@Composable
fun AreaHeader(icon: ImageVector, name: String, action: String? = null, onAction: () -> Unit = {}) {
    val primary = MiuixTheme.colorScheme.primary
    Row(
        Modifier.fillMaxWidth().heightIn(min = 48.dp).padding(start = 8.dp),
        Arrangement.spacedBy(10.dp),
        Alignment.CenterVertically,
    ) {
        SessionIcon(icon, primary, 23.dp)
        Text(
            name,
            fontSize = 20.sp,
            fontWeight = FontWeight.SemiBold,
            color = MiuixTheme.colorScheme.onBackground,
            modifier = Modifier.weight(1f).semantics { heading() },
        )
        if (action != null) {
            Text(
                action,
                fontSize = 15.sp,
                color = primary,
                modifier = Modifier
                    .clip(RoundedCornerShape(10.dp))
                    .clickable(role = Role.Button, onClick = onAction)
                    .padding(horizontal = 10.dp, vertical = 12.dp),
            )
        }
    }
}

/** A computer: all of it is the button. */
@Composable
fun DeviceRow(title: String, sub: String, tag: String?, go: String, faint: Boolean, first: Boolean, onClick: () -> Unit) {
    if (!first) HorizontalDivider(Modifier.padding(horizontal = 18.dp))
    val primary = MiuixTheme.colorScheme.primary
    val quiet = MiuixTheme.colorScheme.onSurfaceVariantSummary
    Row(
        Modifier
            .fillMaxWidth()
            .clickable(role = Role.Button, onClick = onClick)
            .heightIn(min = 70.dp)
            .padding(start = 18.dp, end = 14.dp, top = 11.dp, bottom = 11.dp),
        Arrangement.spacedBy(14.dp),
        Alignment.CenterVertically,
    ) {
        SessionIcon(SessionIcons.Computer, if (faint) quiet else primary, 27.dp, Modifier.alpha(if (faint) 0.7f else 1f))
        Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    title,
                    fontSize = 17.sp,
                    fontWeight = FontWeight.Medium,
                    color = if (faint) quiet else MiuixTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f, fill = false),
                )
                if (tag != null) {
                    Text(
                        tag,
                        fontSize = 11.5.sp,
                        color = primary,
                        maxLines = 1,
                        modifier = Modifier
                            .background(primary.copy(alpha = 0.14f), RoundedCornerShape(9.dp))
                            .padding(horizontal = 7.dp, vertical = 2.dp),
                    )
                }
            }
            if (sub.isNotEmpty()) {
                Text(sub, fontSize = 14.sp, color = quiet, maxLines = 1, overflow = TextOverflow.Ellipsis, style = TextStyle(fontFeatureSettings = "tnum"))
            }
        }
        Text(
            go,
            fontSize = 14.sp,
            fontWeight = FontWeight.SemiBold,
            color = primary,
            maxLines = 1,
            modifier = Modifier
                .background(primary.copy(alpha = 0.14f), RoundedCornerShape(17.dp))
                .padding(horizontal = 15.dp, vertical = 7.dp),
        )
    }
}

/** 123 456 789 012, while only the digits are kept. */
private object InThrees : VisualTransformation {
    override fun filter(text: AnnotatedString) = TransformedText(
        AnnotatedString(text.text.chunked(3).joinToString(" ")),
        object : OffsetMapping {
            override fun originalToTransformed(offset: Int) = if (offset == 0) 0 else offset + (offset - 1) / 3
            override fun transformedToOriginal(offset: Int) = offset - offset / 4
        },
    )
}

/**
 * Where a 设备码 is typed. It goes on by itself after the last digit, or when one was pasted, also with
 * its server or as the page's link. [parse]: UulanNative.deviceCode.
 */
@Composable
fun CodeField(parse: (String) -> String?, onCode: (String) -> Unit) {
    var typed by rememberSaveable { mutableStateOf("") }
    var wrong by rememberSaveable { mutableStateOf(false) }
    val plain = typed.all(Char::isDigit)
    fun take(text: String) {
        val code = parse(text)
        wrong = code.isNullOrEmpty()
        if (!code.isNullOrEmpty()) {
            typed = ""
            onCode(code)
        }
    }
    Column(Modifier.padding(12.dp)) {
        TextField(
            value = typed,
            onValueChange = { next ->
                val digits = next.filterNot { it == ' ' || it == '-' }
                val pasted = next.length > typed.length + 4
                typed = if (digits.all(Char::isDigit)) digits.take(12) else next.trim()
                wrong = false
                if (typed.length == 12 && typed.all(Char::isDigit) || pasted && !typed.all(Char::isDigit)) take(typed)
            },
            label = "输入 12 位设备码",
            useLabelAsPlaceholder = true,
            singleLine = true,
            textStyle = MiuixTheme.textStyles.main.copy(fontSize = 20.sp, fontWeight = FontWeight.Medium, fontFeatureSettings = "tnum"),
            visualTransformation = if (plain) InThrees else VisualTransformation.None,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number, imeAction = ImeAction.Go),
            keyboardActions = KeyboardActions(onGo = { if (typed.isNotEmpty()) take(typed) }),
            modifier = Modifier.fillMaxWidth(),
        )
        if (wrong) {
            Text(
                "设备码不对，再核对一遍",
                fontSize = 13.5.sp,
                color = MiuixTheme.colorScheme.error,
                modifier = Modifier.padding(start = 6.dp, top = 8.dp),
            )
        }
    }
}

/** The page's QR code (uu.grok.eat). */
private val SQUARES = listOf(
    "#######.##......#.#######", "#.....#.......#.#.#.....#", "#.###.#.#..####...#.###.#", "#.###.#.##.#.###..#.###.#",
    "#.###.#.####...##.#.###.#", "#.....#..#..###.#.#.....#", "#######.#.#.#.#.#.#######", ".........#.#..###........",
    "####..#.#......###..###.#", ".........#...#...#.#...#.", "##..###.#....#..#..##....", "###.##.##..#######...##..",
    "#.#.#.#.##.#......###.###", ".#.##..##.##.########...#", ".##...#..##.#.#..##.#.##.", "#..#.#.##.#.##..#..##...#",
    "..##..#.#.##...##########", "........###.##..#...#.#.#", "#######...###...#.#.#.###", "#.....#...#.#..##...#..#.",
    "#.###.#..#####..######.#.", "#.###.#.#.#.#######.#####", "#.###.#.#.####...##.#.##.", "#.....#.##.....#.#..#.#..",
    "#######.##..#.#..#.######",
)

/** The other computer's 「本机」 page: where the switch and the code are. */
@Composable
fun WhereTheCodeIs(modifier: Modifier = Modifier) {
    val colors = MiuixTheme.colorScheme
    val primary = colors.primary
    val card = colors.surfaceContainer
    val back = colors.background
    val text = colors.onSurface
    val line = colors.onSurfaceVariantSummary.copy(alpha = 0.3f)
    val quiet = colors.onSurfaceVariantSummary.copy(alpha = 0.6f)
    val measurer = rememberTextMeasurer()
    Column(modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, bottom = 16.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Box(contentAlignment = Alignment.TopStart) {
            Canvas(
                Modifier.widthIn(max = 420.dp).fillMaxWidth().aspectRatio(340f / 196f)
                    .semantics { contentDescription = "另一台电脑上 uulan 的「本机」页：打开「外网」，下面就是设备码" },
            ) {
                val k = size.width / 340f
                fun at(x: Float, y: Float) = Offset(x * k, y * k)
                fun box(x: Float, y: Float, w: Float, h: Float, r: Float, color: Color, stroke: Float? = null) =
                    drawRoundRect(color, at(x, y), Size(w * k, h * k), CornerRadius(r * k), if (stroke == null) androidx.compose.ui.graphics.drawscope.Fill else Stroke(stroke * k))
                fun bar(x: Float, y: Float, w: Float) = drawLine(quiet, at(x, y), at(x + w, y), 6 * k, StrokeCap.Round)
                fun say(s: String, x: Float, middle: Float, px: Float, color: Color, centred: Boolean = false) {
                    val t = measurer.measure(s, TextStyle(color = color, fontSize = (px * k).toSp(), fontWeight = FontWeight.SemiBold, fontFeatureSettings = "tnum"))
                    drawText(t, topLeft = at(x, middle) - Offset(if (centred) t.size.width / 2f else 0f, t.size.height / 2f))
                }
                box(1f, 1f, 338f, 194f, 12f, back)
                box(1f, 1f, 338f, 194f, 12f, line, 1.5f)
                drawLine(line, at(76f, 1f), at(76f, 195f), 1.5f * k)
                for (x in listOf(15f, 26f, 37f)) drawCircle(quiet, 3.2f * k, at(x, 15f))
                bar(18f, 46f, 36f)
                bar(18f, 66f, 28f)
                box(9f, 79f, 59f, 23f, 6f, primary.copy(alpha = 0.18f))
                say("本机", 38.5f, 90.5f, 12.5f, primary, centred = true)
                bar(18f, 118f, 30f)
                box(92f, 22f, 232f, 152f, 12f, card)
                box(92f, 22f, 232f, 152f, 12f, primary, 1.8f)
                val globe = Stroke(1.8f * k)
                drawCircle(primary, 7f * k, at(114f, 43f), style = globe)
                drawLine(primary, at(107f, 43f), at(121f, 43f), 1.8f * k)
                drawOval(primary, at(111f, 36f), Size(6 * k, 14 * k), style = globe)
                say("外网", 128f, 43f, 15f, text)
                box(274f, 33f, 36f, 20f, 10f, primary)
                drawCircle(Color.White, 7.6f * k, at(300f, 43f))
                say("123 456", 107f, 95f, 24f, primary)
                say("789 012", 107f, 126f, 24f, primary)
                val one = 80f / SQUARES.size
                SQUARES.forEachIndexed { y, row ->
                    row.forEachIndexed { x, c -> if (c == '#') drawRect(text, at(229f + x * one, 76f + y * one), Size(one * k + 0.5f, one * k + 0.5f)) }
                }
            }
        }
        Text(
            "在另一台电脑的「本机」页打开",
            fontSize = 14.sp,
            color = colors.onSurfaceVariantSummary,
            modifier = Modifier.padding(top = 12.dp),
        )
    }
}
