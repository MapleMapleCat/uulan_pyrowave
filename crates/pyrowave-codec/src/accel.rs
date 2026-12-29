//! 硬件加速后端与小波精度档位选择。
//!
//! 这些类型始终存在，即使 crate 编译时关闭了 `vulkan` feature；这样
//! `EncoderOptions` / `DecoderOptions` 的 API 不会随 feature 变化。

/// 编解码器使用的计算后端。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Acceleration {
    /// 有可用 Vulkan 设备时使用 GPU，否则静默回退到 CPU。
    #[default]
    Auto,
    /// 强制 CPU（多线程 Rayon）。
    Cpu,
    /// 强制 Vulkan；初始化失败时返回错误而不是回退。
    Vulkan,
}

impl Acceleration {
    /// 是否允许尝试 Vulkan。
    #[inline]
    pub fn allows_vulkan(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    /// 是否要求必须使用 Vulkan。
    #[inline]
    pub fn requires_vulkan(self) -> bool {
        matches!(self, Self::Vulkan)
    }
}

/// 小波金字塔与 DWT/IDWT 精度档位（对齐原版 `PYROWAVE_PRECISION` 0 / 1 / 2）。
///
/// 仅影响 Vulkan GPU 路径；CPU 路径始终以 `f32` 执行。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// `0`：全 FP16（全部 5 层金字塔均为 `R16_SFLOAT`，DWT/IDWT 算术与共享内存均用 FP16；
    /// 若设备不支持 `shaderFloat16` 则自动回退到 [`Precision::Mixed`]；编码端基础量化分辨率从 6 位起步、上限 512）。
    Fp16 = 0,
    /// `1`（默认）：混合精度（前 2 层高分辨率 `level 0..1` 存为 `R16_SFLOAT`，后 3 层低分辨率
    /// `level 2..4` 存为 `R32_SFLOAT`；DWT/IDWT 算术与共享内存均用 FP32，避免多级 SLM FP16 隐式截断）。
    #[default]
    Mixed = 1,
    /// `2`：全 FP32（全部 5 层金字塔均为 `R32_SFLOAT`，DWT/IDWT 算术与共享内存全用 FP32，
    /// 与 CPU `f32` 路径逐位一致）。
    Fp32 = 2,
}

impl Precision {
    /// 返回与原版 `PYROWAVE_PRECISION` 对应的数值编码（`0` / `1` / `2`）。
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// 从 `0` / `1` / `2` 构造精度档位。
    #[inline]
    pub const fn from_level(level: u8) -> Option<Self> {
        match level {
            0 => Some(Self::Fp16),
            1 => Some(Self::Mixed),
            2 => Some(Self::Fp32),
            _ => None,
        }
    }

    /// 从字符串解析精度档位（支持 `"0"`/`"1"`/`"2"` 或 `"fp16"`/`"mixed"`/`"fp32"`）。
    pub fn parse_str(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "0" | "fp16" => Some(Self::Fp16),
            "1" | "mixed" => Some(Self::Mixed),
            "2" | "fp32" => Some(Self::Fp32),
            _ => None,
        }
    }

    /// 读取环境变量 `PYROWAVE_PRECISION`；未设置或非法时返回默认值 [`Precision::Mixed`]。
    pub fn from_env() -> Self {
        std::env::var("PYROWAVE_PRECISION")
            .ok()
            .and_then(|v| Self::parse_str(&v))
            .unwrap_or_default()
    }

    /// 返回简短可读名称（`"fp16"` / `"mixed"` / `"fp32"`）。
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Mixed => "mixed",
            Self::Fp32 => "fp32",
        }
    }
}
