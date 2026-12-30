package com.uulan.app.input

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/**
 * The keys of the keyboard bar. A modifier that is only tapped stays down until the next key; tapped
 * once more it goes up, which is that key pressed alone. One held under a finger (电脑键盘) is down for
 * as long as that, whatever is pressed meanwhile, as on a real keyboard.
 */
class HeldModifiers(
    private val send: (code: Int, down: Boolean) -> Unit,
    private val now: () -> Long,
) {
    /** The modifiers that are down over there. */
    var held by mutableStateOf(emptySet<Int>())
        private set

    private class Finger(val at: Long, val wasHeld: Boolean) {
        var used = false
    }

    /** The modifiers under a finger now. */
    private val fingers = HashMap<Int, Finger>()

    /** Those tapped earlier that a key has gone with: they go up with it, or before the next one. */
    private val spent = HashSet<Int>()

    fun modifierDown(code: Int) {
        if (code in fingers) return
        val wasHeld = code in held
        fingers[code] = Finger(now(), wasHeld)
        if (!wasHeld) {
            held = held + code
            send(code, true)
        }
    }

    /** [cancelled]: the system took the finger away; it was no tap. */
    fun modifierUp(code: Int, cancelled: Boolean = false) {
        val finger = fingers.remove(code) ?: return
        val tapped = !cancelled && !finger.used && now() - finger.at < TAP_MS
        if (tapped && !finger.wasHeld) return
        lift(setOf(code))
    }

    fun keyDown(code: Int) {
        lift(spent.toSet())
        fingers.values.forEach { it.used = true }
        spent += held - fingers.keys
        send(code, true)
    }

    fun keyUp(code: Int) {
        send(code, false)
        lift(spent.toSet())
    }

    /** Held down, a key comes again and again. */
    fun keyAgain(code: Int) = send(code, true)

    fun toggle(code: Int) {
        modifierDown(code)
        modifierUp(code)
    }

    fun press(code: Int) {
        keyDown(code)
        keyUp(code)
    }

    /** All that no finger is on. */
    fun release() = lift(held)

    private fun lift(codes: Set<Int>) {
        val up = codes.filter { it in held && it !in fingers }
        spent -= codes
        if (up.isEmpty()) return
        held = held - up.toSet()
        up.forEach { send(it, false) }
    }

    private companion object {
        /** A modifier held longer than this was held, not tapped. */
        const val TAP_MS = 300L
    }
}
