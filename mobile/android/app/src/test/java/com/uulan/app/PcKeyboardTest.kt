package com.uulan.app

import com.uulan.app.input.HeldModifiers
import com.uulan.app.input.Keys
import com.uulan.app.input.PcKeyboard
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PcKeyboardTest {
    private val sent = ArrayList<String>()
    private var time = 0L
    private val keys = HeldModifiers({ code, down -> sent += (if (down) "+" else "-") + NAMES.getValue(code) }, { time })

    private fun sent(): String = sent.joinToString(" ").also { sent.clear() }

    @Test
    fun aTappedModifierGoesWithTheNextKeyOnly() {
        keys.toggle(Keys.CTRL)
        assertEquals("+ctrl", sent())
        assertEquals(setOf(Keys.CTRL), keys.held)
        keys.press(C)
        assertEquals("+c -c -ctrl", sent())
        keys.press(C)
        assertEquals("+c -c", sent())
    }

    @Test
    fun tappedTwiceItIsPressedAlone() {
        keys.toggle(Keys.WIN)
        keys.toggle(Keys.WIN)
        assertEquals("+win -win", sent())
        assertTrue(keys.held.isEmpty())
    }

    @Test
    fun aModifierUnderAFingerStaysForEveryKey() {
        keys.modifierDown(Keys.CTRL)
        keys.press(C)
        keys.press(V)
        assertEquals("+ctrl +c -c +v -v", sent())
        // However short that was: it was no tap.
        keys.modifierUp(Keys.CTRL)
        assertEquals("-ctrl", sent())
    }

    @Test
    fun heldForAWhileOrCancelledItDoesNotStay() {
        keys.modifierDown(Keys.CTRL)
        time += 1000
        keys.modifierUp(Keys.CTRL)
        assertEquals("+ctrl -ctrl", sent())
        keys.modifierDown(Keys.CTRL)
        keys.modifierUp(Keys.CTRL, cancelled = true)
        assertEquals("+ctrl -ctrl", sent())
    }

    @Test
    fun aTappedAndAHeldModifierTogether() {
        keys.modifierDown(Keys.CTRL)
        keys.toggle(Keys.SHIFT)
        keys.press(C)
        assertEquals("+ctrl +shift +c -c -shift", sent())
        keys.press(V)
        keys.modifierUp(Keys.CTRL)
        assertEquals("+v -v -ctrl", sent())
    }

    /** Typing fast, the next key is down before the last one is up. */
    @Test
    fun shiftIsForOneKeyWhenKeysOverlap() {
        keys.toggle(Keys.SHIFT)
        keys.keyDown(C)
        keys.keyDown(V)
        keys.keyUp(C)
        keys.keyUp(V)
        assertEquals("+shift +c -shift +v -c -v", sent())
    }

    /** A modifier tapped while the last key is still down is for the next one. */
    @Test
    fun aKeyComingUpLeavesALaterModifierAlone() {
        keys.keyDown(C)
        keys.toggle(Keys.CTRL)
        keys.keyUp(C)
        assertEquals("+c +ctrl -c", sent())
        keys.press(V)
        assertEquals("+v -v -ctrl", sent())
    }

    @Test
    fun repeatsKeepTheModifier() {
        keys.toggle(Keys.SHIFT)
        keys.keyDown(C)
        keys.keyAgain(C)
        keys.keyAgain(C)
        keys.keyUp(C)
        assertEquals("+shift +c +c +c -c -shift", sent())
    }

    @Test
    fun closingLiftsAllButWhatAFingerIsOn() {
        keys.toggle(Keys.SHIFT)
        keys.modifierDown(Keys.CTRL)
        keys.release()
        assertEquals("+shift +ctrl -shift", sent())
        keys.modifierUp(Keys.CTRL, cancelled = true)
        assertEquals("-ctrl", sent())
    }

    @Test
    fun readsTheSharedLayout() {
        val key = """{"code":2,"label":"1","shift":"!","width":1.0,"modifier":false,"types":true,"repeats":true}"""
        val win = """{"code":57435,"label":"Win","shift":null,"width":1.25,"modifier":true,"types":false,"repeats":false}"""
        val k = PcKeyboard.fromJson("""{"strip":[$win],"wide":{"units":16.0,"rows":[[$key,$win],[$win]]},"tall":{"units":10.0,"rows":[]}}""")
        assertEquals(16f, k.wide.units)
        assertEquals(listOf(2, 1), k.wide.rows.map { it.size })
        assertEquals("!", k.wide.rows[0][0].shift)
        assertNull(k.strip[0].shift)
        assertEquals(Keys.WIN, k.strip[0].code)
        assertTrue(k.strip[0].modifier)
    }

    private companion object {
        const val C = 0x2E
        const val V = 0x2F
        val NAMES = mapOf(C to "c", V to "v", Keys.CTRL to "ctrl", Keys.SHIFT to "shift", Keys.WIN to "win")
    }
}
