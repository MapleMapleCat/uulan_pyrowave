// HT-PyroPaCo v2 GPU 公共辅助函数（纯 32-bit 整数运算，与 CPU `block_codec.rs` 逐比特一致）。

// 从 (lo, hi) 抽取 8x8 槽第 y 行（0..7）的 8-bit 行掩码。
uint sig_row8(uint lo, uint hi, uint y) {
    uint w = (y < 4u) ? lo : hi;
    return (w >> ((y & 3u) * 8u)) & 0xffu;
}

// 4-bit 偶/奇位交织（将 4x2 子块两行 4-bit 拼为 v1 Raw 平面字节，8 ALU op 零访存）。
uint interleave4(uint a, uint b) {
    a = (a | (a << 2u)) & 0x33u;
    a = (a | (a << 1u)) & 0x55u;
    b = (b | (b << 2u)) & 0x33u;
    b = (b | (b << 1u)) & 0x55u;
    return a | (b << 1u);
}

// 从 8x8 位平面掩码抽取指定 4x4 tile (tx,ty) 内 2x2 quad (qx,qy) 的 4-bit 掩码。
uint extract_quad4(uint lo, uint hi, uint tx, uint ty, uint qx, uint qy) {
    uint x0 = tx * 4u + qx * 2u;
    uint y0 = ty * 4u + qy * 2u;
    uint r0 = (sig_row8(lo, hi, y0) >> x0) & 3u;
    uint r1 = (sig_row8(lo, hi, y0 + 1u) >> x0) & 3u;
    return r0 | (r1 << 2u);
}

// 将 2x2 quad 内尚未显著位置上的新显著位紧密打包为 k_insig 位符号。
uint pack_insig_bits(uint new4, uint old4) {
    uint insig = (~old4) & 0xfu;
    uint sym = 0u;
    uint pos = 0u;
    while (insig != 0u) {
        uint b = uint(findLSB(insig));
        insig &= insig - 1u;
        sym |= (((new4 >> b) & 1u) << pos);
        pos++;
    }
    return sym;
}

// `pack_insig_bits` 的逆变换：将 k_insig 位符号展开回 2x2 quad 的 4-bit 掩码。
uint unpack_insig_bits(uint sym, uint old4) {
    uint insig = (~old4) & 0xfu;
    uint pat = 0u;
    uint pos = 0u;
    while (insig != 0u) {
        uint b = uint(findLSB(insig));
        insig &= insig - 1u;
        if (((sym >> pos) & 1u) != 0u) {
            pat |= (1u << b);
        }
        pos++;
    }
    return pat;
}

// 与 CPU `uulan_pyrowave::quant::scale::quantize_code_word` 逐位一致。
uint quantize_code_word(uint control_word, uint q) {
    if (q == 0u || control_word == 0u) return control_word;
    uint q_bits = (control_word >> 16u) & 0xfu;
    uint sub_q = min(q_bits, q);
    q_bits -= sub_q;
    q -= sub_q;
    uint word = control_word;
    if (q != 0u) {
        q = min(q, 3u);
        uint p0 = control_word & 0x5555u;
        uint p1 = (control_word & 0xaaaau) >> 1u;
        uint p2 = p0 & p1;
        for (uint i = 0u; i < q; i++) {
            p0 = p1;
            p1 = p2;
            p2 = 0u;
        }
        p0 &= ~p1;
        word = (word & ~0xffffu) | ((p0 | (p1 << 1u)) & 0xffffu);
    }
    return (word & ~(0xfu << 16u)) | (q_bits << 16u);
}

// SWAR 无循环求 8 个 2-bit 域之和 + q_bits*8（7 ALU op）。
uint plane_bytes_for_code(uint cw) {
    uint f = cw & 0xffffu;
    uint s1 = (f & 0x3333u) + ((f >> 2u) & 0x3333u);
    uint s2 = (s1 & 0x0f0fu) + ((s1 >> 4u) & 0x0f0fu);
    return ((cw >> 16u) & 0xfu) * 8u + (s2 & 0xffu) + (s2 >> 8u);
}

// 8-bit 块量化码转 IEEE-754 f32 步长。
float decode_quant_step(uint code) {
    return uintBitsToFloat(((131u - (code >> 3u)) << 23u) | ((code & 7u) << 20u));
}

// 4-bit 块自适应缩放码反函数：code/8 + 0.25。
float decode_quant_scale(uint code) {
    return float(code & 0xfu) * 0.125 + 0.25;
}
