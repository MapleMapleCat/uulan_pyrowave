package com.uulan.app.ui

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import androidx.compose.ui.graphics.toArgb
import com.uulan.app.input.HeldModifiers
import com.uulan.app.input.Keys
import com.uulan.app.input.PcKey
import com.uulan.app.input.PcKeyBlock
import kotlin.math.min
import kotlin.math.roundToInt

private const val TYPES = 0x2EFFFFFF
private const val DOES = 0x17FFFFFF
private const val PRESSED = 0x80FFFFFF.toInt()
private const val CORNER_TEXT = 0x94FFFFFF.toInt()

/** As a computer repeats a key that is held down. */
private const val REPEAT_AFTER_MS = 400L
private const val REPEAT_EVERY_MS = 40L

/** Keys get no wider than this on a tablet. */
private const val MAX_KEY_DP = 64f

/** Where 电脑键盘 is: along the bottom, in pixels. */
data class PcKeyboardPlace(val rowHeight: Int, val left: Int, val right: Int, val bottom: Int)

/**
 * The keys of 电脑键盘. Android views inside SessionSurfaceView for the same reason as the mouse buttons:
 * every finger works the key it is on, also while another one is on the picture (Ctrl held, and a click).
 */
@SuppressLint("ViewConstructor")
class PcKeyboardView(context: Context) : ViewGroup(context) {
    var haptic = true
    var keys: HeldModifiers? = null

    private val density = resources.displayMetrics.density
    private var block: PcKeyBlock? = null
    private var place = PcKeyboardPlace(0, 0, 0, 0)
    private var held = emptySet<Int>()

    /** The key pressed last, while it is held down. */
    private var repeating: PcKey? = null
    private val again = object : Runnable {
        override fun run() {
            val key = repeating ?: return
            keys?.keyAgain(key.code)
            postDelayed(this, REPEAT_EVERY_MS)
        }
    }

    init {
        setBackgroundColor(PanelStyle.Ground.toArgb())
        visibility = GONE
    }

    /** Null [block]: none is shown. [held]: the modifiers that are down. */
    fun show(block: PcKeyBlock?, place: PcKeyboardPlace, held: Set<Int>) {
        if (this.block !== block) {
            // (Views taken away lift their keys.)
            removeAllViews()
            this.block = block
            block?.rows?.forEach { row -> row.forEach { addView(KeyView(it)) } }
            visibility = if (block == null) GONE else VISIBLE
            this.held = emptySet()
            requestLayout()
        }
        if (this.place != place) {
            this.place = place
            requestLayout()
        }
        if (this.held != held) {
            this.held = held
            for (i in 0 until childCount) getChildAt(i).invalidate()
        }
    }

    private val shifted get() = Keys.SHIFT in held || Keys.SHIFT_RIGHT in held

    private fun press(key: PcKey) {
        val to = keys ?: return
        if (haptic) performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        if (key.modifier) return to.modifierDown(key.code)
        to.keyDown(key.code)
        removeCallbacks(again)
        repeating = key.takeIf { it.repeats }
        if (repeating != null) postDelayed(again, REPEAT_AFTER_MS)
    }

    private fun lift(key: PcKey, cancelled: Boolean) {
        if (repeating == key) {
            removeCallbacks(again)
            repeating = null
        }
        if (key.modifier) keys?.modifierUp(key.code, cancelled) else keys?.keyUp(key.code)
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val rows = block?.rows?.size ?: 0
        setMeasuredDimension(MeasureSpec.getSize(widthMeasureSpec), rows * place.rowHeight + place.bottom)
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val block = block ?: return
        val room = (width - place.left - place.right).toFloat()
        val unit = min(room / block.units, MAX_KEY_DP * density)
        val start = place.left + (room - unit * block.units) / 2
        var i = 0
        block.rows.forEachIndexed { y, row ->
            var x = start
            for (key in row) {
                val end = x + key.width * unit
                getChildAt(i++).layout(x.roundToInt(), y * place.rowHeight, end.roundToInt(), (y + 1) * place.rowHeight)
                x = end
            }
        }
    }

    /** What is between and beside the keys is not the picture either. */
    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean = true

    override fun onHoverEvent(event: MotionEvent): Boolean = true

    /** One key, with its part of the gaps around it, so that no touch falls between two. */
    private inner class KeyView(private val key: PcKey) : View(context) {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER }
        private var down = false
        private var finger = 0

        init {
            contentDescription = key.label
            // For a screen reader; a finger's touches are handled below.
            setOnClickListener {
                press(key)
                lift(key, cancelled = false)
            }
            // A real keyboard's keys go on to the computer, not from key to key here.
            isFocusable = false
        }

        @SuppressLint("ClickableViewAccessibility")
        override fun onTouchEvent(event: MotionEvent): Boolean {
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    finger = event.getPointerId(0)
                    down = true
                    press(key)
                    invalidate()
                }
                // (A finger beside the keys may be handed to one that is down.)
                MotionEvent.ACTION_POINTER_UP -> if (event.getPointerId(event.actionIndex) == finger) up(false)
                MotionEvent.ACTION_UP -> up(false)
                MotionEvent.ACTION_CANCEL -> up(true)
            }
            return true
        }

        private fun up(cancelled: Boolean) {
            if (!down) return
            down = false
            lift(key, cancelled)
            invalidate()
        }

        override fun onVisibilityChanged(changedView: View, visibility: Int) {
            super.onVisibilityChanged(changedView, visibility)
            if (visibility != VISIBLE) up(true)
        }

        override fun onDetachedFromWindow() {
            up(true)
            super.onDetachedFromWindow()
        }

        override fun onDraw(canvas: Canvas) {
            val gap = 2.5f * density
            paint.color = when {
                key.modifier && key.code in held -> PanelStyle.Accent.toArgb()
                down -> PRESSED
                key.types -> TYPES
                else -> DOES
            }
            canvas.drawRoundRect(gap, gap, width - gap, height - gap, 7f * density, 7f * density, paint)
            val main = if (shifted) key.shift ?: key.label else key.label
            val other = if (key.shift == null) null else if (shifted) key.label else key.shift
            paint.color = Color.WHITE
            paint.typeface = MEDIUM
            write(canvas, main, if (main.length == 1) 17f else 12.5f, width / 2f, height / 2f, width - 2 * gap - 4f * density)
            if (other != null) {
                paint.color = CORNER_TEXT
                paint.typeface = Typeface.DEFAULT
                write(canvas, other, 10.5f, width - gap - 7.5f * density, gap + 8.5f * density, width.toFloat())
            }
        }

        /** In the middle of ([x], [y]), smaller if it wouldn't fit in [room]. */
        private fun write(canvas: Canvas, text: String, sizeDp: Float, x: Float, y: Float, room: Float) {
            paint.textSize = sizeDp * density
            val w = paint.measureText(text)
            if (w > room) paint.textSize *= room / w
            canvas.drawText(text, x, y - (paint.ascent() + paint.descent()) / 2, paint)
        }
    }

    private companion object {
        val MEDIUM: Typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
    }
}
