//! 把 `src/gpu/shaders/*.comp` 用 Vulkan SDK 的 `glslc` 编成 SPIR-V。
//!
//! 产物写进 `OUT_DIR`，由 `shaders.rs` 用 `include_bytes!` 内嵌，运行时直接
//! `vkCreateShaderModule`，不再依赖 WGSL 解析器。
//!
//! `glslc` 的查找顺序：`GLSLC` 环境变量 → `VULKAN_SDK/Bin` → 常见的
//! `C:\VulkanSDK\<版本>\Bin` → `PATH`。找不到时给出明确的安装提示。

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // CPU-only 构建不需要着色器，也不应该要求装了 Vulkan SDK。
    if std::env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("out dir"));
    let shader_dir = manifest.join("src/gpu/shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());

    let glslc = find_glslc().unwrap_or_else(|| {
        panic!(
            "找不到 glslc：请安装 Vulkan SDK（https://sdk.lunarg.com/sdk/download/latest/windows/vulkan-sdk.exe），\
             或把 GLSLC 环境变量指向 glslc.exe"
        )
    });

    let mut sources: Vec<PathBuf> = std::fs::read_dir(&shader_dir)
        .expect("read shader dir")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            (path.extension()? == "comp").then_some(path)
        })
        .collect();
    sources.sort();

    for source in sources {
        // `.comp` 后缀交给 -fshader-stage，这里只需要去掉扩展名。
        let stem = source
            .file_stem()
            .expect("shader stem")
            .to_string_lossy()
            .into_owned();
        if stem == "dwt" || stem == "idwt" {
            // 仅正/逆 DWT 需按 PRECISION 宏（0=fp16, 1=mixed, 2=fp32）分别编译三份 SPIR-V，
            // 因为不同精度档位会切换共享内存元素类型与算术精度（无法单靠特化常量表达）。
            // `--target-env=vulkan1.2` 启用 8/16-bit storage 与 subgroup 算术指令支持。
            for (suffix, prec) in [("fp16", "0"), ("mixed", "1"), ("fp32", "2")] {
                let spv = out_dir.join(format!("{stem}_{suffix}.spv"));
                let status = Command::new(&glslc)
                    .arg("-fshader-stage=compute")
                    .arg("-O")
                    .arg("--target-env=vulkan1.2")
                    .arg(format!("-I{}", shader_dir.display()))
                    .arg(format!("-DPRECISION={prec}"))
                    .arg("-o")
                    .arg(&spv)
                    .arg(&source)
                    .status()
                    .unwrap_or_else(|e| panic!("运行 glslc 失败: {e}"));
                assert!(
                    status.success(),
                    "glslc 编译 {} (PRECISION={prec}) 失败（退出码 {:?}）",
                    source.display(),
                    status.code()
                );
            }
        } else if stem == "dequant" {
            // `dequant.comp` 按存储图像格式（r16f/r32f）与角色（解码端 dequant / 编码端 update_ref）
            // 编译 4 份 SPIR-V，既避免依赖 shaderStorageImageReadWithoutFormat，又保证编解码重建逐位同构。
            for (out_name, fmt, upd) in [
                ("dequant_r16f", "r16f", "0"),
                ("dequant_r32f", "r32f", "0"),
                ("update_ref_r16f", "r16f", "1"),
                ("update_ref_r32f", "r32f", "1"),
            ] {
                let spv = out_dir.join(format!("{out_name}.spv"));
                let status = Command::new(&glslc)
                    .arg("-fshader-stage=compute")
                    .arg("-O")
                    .arg("--target-env=vulkan1.2")
                    .arg(format!("-I{}", shader_dir.display()))
                    .arg(format!("-DCOEFF_FMT={fmt}"))
                    .arg(format!("-DUPDATE_REF={upd}"))
                    .arg("-o")
                    .arg(&spv)
                    .arg(&source)
                    .status()
                    .unwrap_or_else(|e| panic!("运行 glslc 失败: {e}"));
                assert!(
                    status.success(),
                    "glslc 编译 {} ({out_name}) 失败（退出码 {:?}）",
                    source.display(),
                    status.code()
                );
            }
        } else {
            // 其余着色器（quant/dequant/rdo_*/pack/orig_pack/scaler）精度固定，
            // 仅需编译单份 SPIR-V；变体参数在运行时通过 specialization constants 注入。
            let spv = out_dir.join(format!("{stem}.spv"));
            let status = Command::new(&glslc)
                .arg("-fshader-stage=compute")
                .arg("-O")
                .arg("--target-env=vulkan1.2")
                .arg(format!("-I{}", shader_dir.display()))
                .arg("-o")
                .arg(&spv)
                .arg(&source)
                .status()
                .unwrap_or_else(|e| panic!("运行 glslc 失败: {e}"));
            assert!(
                status.success(),
                "glslc 编译 {} 失败（退出码 {:?}）",
                source.display(),
                status.code()
            );
        }
        println!("cargo:rerun-if-changed={}", source.display());
    }
}

/// 按优先级查找 `glslc`。
fn find_glslc() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GLSLC") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let exe = if cfg!(windows) { "glslc.exe" } else { "glslc" };
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let candidate = Path::new(&sdk).join("Bin").join(exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    // 官方安装器默认装在 C:\VulkanSDK\<版本>\Bin，取版本号最大的一个。
    if let Ok(entries) = std::fs::read_dir(r"C:\VulkanSDK") {
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(|entry| {
                let candidate = entry.ok()?.path().join("Bin").join(exe);
                candidate.is_file().then_some(candidate)
            })
            .collect();
        candidates.sort();
        if let Some(last) = candidates.pop() {
            return Some(last);
        }
    }
    // 最后交给 PATH。
    Some(PathBuf::from(exe))
}
