package com.uulan.app.input

import org.json.JSONArray
import org.json.JSONObject

/** A key of 电脑键盘 (crates/core/src/pc_keyboard.rs). */
data class PcKey(
    val code: Int,
    val label: String,
    /** What it types with Shift, where that is another sign. */
    val shift: String?,
    /** In keys of the ordinary width. */
    val width: Float,
    val modifier: Boolean,
    /** It types something: drawn lighter than the keys that do something. */
    val types: Boolean,
    val repeats: Boolean,
)

/** Rows of keys, each [units] wide. */
class PcKeyBlock(val units: Float, val rows: List<List<PcKey>>)

/** 电脑键盘: a computer's keyboard on this screen, in the shape for a wide or a narrow one. */
class PcKeyboard(val strip: List<PcKey>, val wide: PcKeyBlock, val tall: PcKeyBlock) {
    companion object {
        fun fromJson(raw: String): PcKeyboard {
            val o = JSONObject(raw)
            return PcKeyboard(keys(o.getJSONArray("strip")), block(o.getJSONObject("wide")), block(o.getJSONObject("tall")))
        }

        private fun block(o: JSONObject): PcKeyBlock {
            val rows = o.getJSONArray("rows")
            return PcKeyBlock(o.getDouble("units").toFloat(), List(rows.length()) { keys(rows.getJSONArray(it)) })
        }

        private fun keys(a: JSONArray): List<PcKey> = List(a.length()) {
            val k = a.getJSONObject(it)
            PcKey(
                code = k.getInt("code"),
                label = k.getString("label"),
                shift = if (k.isNull("shift")) null else k.getString("shift"),
                width = k.getDouble("width").toFloat(),
                modifier = k.getBoolean("modifier"),
                types = k.getBoolean("types"),
                repeats = k.getBoolean("repeats"),
            )
        }
    }
}
