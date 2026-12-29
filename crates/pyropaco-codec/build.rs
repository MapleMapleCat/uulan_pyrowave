//! 构建期使用 `glslc` 编译 HT-PyroPaCo v2 着色器与直接复用的 PyroWave 通用着色器（DWT / iDWT / RDO / NV12 / RGBA）。

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_VULKAN").is_none() {
        return;
    }

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("out dir"));
    let paco_dir = manifest.join("src/gpu/shaders");
    let pw_dir = manifest.join("../pyrowave-codec/src/gpu/shaders");

    println!("cargo:rerun-if-changed={}", paco_dir.display());
    println!("cargo:rerun-if-changed={}", paco_dir.join("paco_common.glsl").display());

    let glslc = find_glslc().expect("找不到 glslc，请安装 Vulkan SDK 或设置 GLSLC 环境变量");

    let compile = |src: &Path, out_name: &str, inc: &Path, defines: &[&str]| {
        println!("cargo:rerun-if-changed={}", src.display());
        let spv = out_dir.join(format!("{out_name}.spv"));
        let mut cmd = Command::new(&glslc);
        cmd.arg("-fshader-stage=compute")
            .arg("-O")
            .arg("--target-env=vulkan1.2")
            .arg(format!("-I{}", inc.display()));
        for d in defines {
            cmd.arg(format!("-D{d}"));
        }
        cmd.arg("-o").arg(&spv).arg(src);
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("运行 glslc 失败: {e}"));
        assert!(
            status.success(),
            "glslc 编译 {} ({out_name}) 失败（退出码 {:?}）",
            src.display(),
            status.code()
        );
    };

    // 1) HT-PyroPaCo v2 专用内核
    compile(&paco_dir.join("ht_quant.comp"), "ht_quant", &paco_dir, &[]);
    compile(&paco_dir.join("ht_pack.comp"), "ht_pack", &paco_dir, &[]);
    compile(
        &paco_dir.join("ht_dequant.comp"),
        "ht_dequant_r16f",
        &paco_dir,
        &["COEFF_FMT=r16f", "UPDATE_REF=0"],
    );
    compile(
        &paco_dir.join("ht_dequant.comp"),
        "ht_dequant_r32f",
        &paco_dir,
        &["COEFF_FMT=r32f", "UPDATE_REF=0"],
    );
    compile(
        &paco_dir.join("ht_dequant.comp"),
        "ht_update_ref_r16f",
        &paco_dir,
        &["COEFF_FMT=r16f", "UPDATE_REF=1"],
    );
    compile(
        &paco_dir.join("ht_dequant.comp"),
        "ht_update_ref_r32f",
        &paco_dir,
        &["COEFF_FMT=r32f", "UPDATE_REF=1"],
    );

    // 2) 直接复用 uulan-pyrowave 的 DWT / iDWT / RDO / NV12 / RGBA 着色器（不复制副本）
    for (suffix, prec) in [("fp16", "0"), ("mixed", "1"), ("fp32", "2")] {
        compile(
            &pw_dir.join("dwt.comp"),
            &format!("dwt_{suffix}"),
            &pw_dir,
            &[&format!("PRECISION={prec}")],
        );
        compile(
            &pw_dir.join("idwt.comp"),
            &format!("idwt_{suffix}"),
            &pw_dir,
            &[&format!("PRECISION={prec}")],
        );
    }
    compile(
        &pw_dir.join("rdo_analyze.comp"),
        "rdo_analyze",
        &pw_dir,
        &["HT_PACO=1"],
    );
    for name in [
        "rdo_finalize",
        "rdo_resolve",
        "nv12_uv",
        "ycbcr_to_rgba",
    ] {
        compile(&pw_dir.join(format!("{name}.comp")), name, &pw_dir, &[]);
    }
}

fn find_glslc() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GLSLC") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe = if cfg!(windows) { "glslc.exe" } else { "glslc" };
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let p = Path::new(&sdk).join("Bin").join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(entries) = std::fs::read_dir(r"C:\VulkanSDK") {
        let mut cands: Vec<PathBuf> = entries
            .filter_map(|e| {
                let p = e.ok()?.path().join("Bin").join(exe);
                p.is_file().then_some(p)
            })
            .collect();
        cands.sort();
        if let Some(last) = cands.pop() {
            return Some(last);
        }
    }
    Some(PathBuf::from(exe))
}
