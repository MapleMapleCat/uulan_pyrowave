#ifndef CONSTANTS_H_
#define CONSTANTS_H_

// PyroWave 控制字（32-bit control_word）高位元数据字段的位偏移与位宽定义。
// 供上游参考打包着色器 `orig_pack.comp` 包含使用，字段布局如下（从低位到高位）：
// - bits [ 0..15]（16 bit）：8 个 4x2 子块各自的 2-bit 额外位平面数（plane_code，范围 0..3）；
// - bits [16..19]（ 4 bit）：公共基础位平面数（q_bits / quality，范围 0..15）；
// - bits [20..23]（ 4 bit）：4-bit 块自适应量化缩放码（scale_code，范围 0..15）；
// - bits [24..31]（ 8 bit）：保留未用（写为 0）。
// 其中 bits [16..23] 共 8 bit 会作为一个完整字节（qscale 字节）直接写入 v1 码流。

// 公共基础位平面数（q_bits）在控制字中的起始位偏移与位宽（占 bits [16..19]，与低 16 位子块字段 2 字节对齐）。
const int Q_PLANES_OFFSET = 16;
const int Q_PLANES_BITS = 4;

// 块自适应量化缩放码（quant_scale）在控制字中的起始位偏移与位宽（占 bits [20..23]，紧随 q_bits 拼成 1 字节 qscale）。
const int QUANT_SCALE_OFFSET = 20;
const int QUANT_SCALE_BITS = 4;

#endif