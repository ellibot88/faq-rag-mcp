use std::path::PathBuf;
use std::process::{Command, Stdio};

#[test]
fn exits_without_api_key() {
    // `env!` fails the unused-dependency compile cargo runs before the real
    // test build, because that pass does not set CARGO_BIN_EXE_*.
    let exe = option_env!("CARGO_BIN_EXE_faq_rag_mcp")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/debug/faq-rag-mcp")
        });
    assert!(
        exe.is_file(),
        "server binary missing at {}",
        exe.display()
    );
    let output = Command::new(&exe)
        .env_remove("OPENAI_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn binary");
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(err.contains("OPENAI_API_KEY"), "stderr was: {err}");
}
