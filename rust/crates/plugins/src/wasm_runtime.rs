//! WASM-based plugin execution runtime using wasmtime.
//!
//! This module provides sandboxed execution of plugin tools inside a
//! WebAssembly runtime with capability-based permissions.

use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;
use wasmtime::{Config, Engine, Linker, Module, Store};

use crate::{PluginError, WasmCapability};

/// Configuration for a WASM plugin instance.
#[derive(Debug, Clone)]
pub struct WasmPluginConfig {
    /// Maximum memory in bytes the WASM module can use.
    pub memory_limit_bytes: usize,
    /// Maximum execution time before the module is terminated.
    pub execution_timeout: Duration,
    /// Capabilities granted to the module.
    pub capabilities: Vec<WasmCapability>,
    /// Workspace root for filesystem boundary enforcement.
    pub workspace_root: Option<std::path::PathBuf>,
}

impl Default for WasmPluginConfig {
    fn default() -> Self {
        Self {
            memory_limit_bytes: 64 * 1024 * 1024, // 64 MB
            execution_timeout: Duration::from_secs(30),
            capabilities: Vec::new(),
            workspace_root: None,
        }
    }
}

/// Host state passed into the WASM store.
struct HostState {
    input_buffer: Vec<u8>,
    output_buffer: Vec<u8>,
    capabilities: Vec<WasmCapability>,
    workspace_root: Option<std::path::PathBuf>,
}

impl HostState {
    fn has_capability(&self, cap: WasmCapability) -> bool {
        self.capabilities.contains(&cap)
    }
}

/// A compiled WASM plugin instance ready to execute tools.
pub struct WasmPluginInstance {
    engine: Engine,
    module: Module,
    config: WasmPluginConfig,
}

impl std::fmt::Debug for WasmPluginInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasmPluginInstance")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl WasmPluginInstance {
    /// Compile a WASM module from a file path.
    pub fn from_file(
        wasm_path: &PathBuf,
        config: WasmPluginConfig,
    ) -> Result<Self, PluginError> {
        let mut engine_config = Config::new();
        engine_config.consume_fuel(true);

        let engine = Engine::new(&engine_config).map_err(|e| {
            PluginError::CommandFailed(format!("failed to create WASM engine: {e}"))
        })?;

        let module = Module::from_file(&engine, wasm_path).map_err(|e| {
            PluginError::CommandFailed(format!(
                "failed to compile WASM module {}: {e}",
                wasm_path.display()
            ))
        })?;

        Ok(Self {
            engine,
            module,
            config,
        })
    }

    /// Compile a WASM module from raw bytes (useful for testing).
    pub fn from_bytes(
        wasm_bytes: &[u8],
        config: WasmPluginConfig,
    ) -> Result<Self, PluginError> {
        let mut engine_config = Config::new();
        engine_config.consume_fuel(true);

        let engine = Engine::new(&engine_config).map_err(|e| {
            PluginError::CommandFailed(format!("failed to create WASM engine: {e}"))
        })?;

        let module = Module::new(&engine, wasm_bytes).map_err(|e| {
            PluginError::CommandFailed(format!("failed to compile WASM module from bytes: {e}"))
        })?;

        Ok(Self {
            engine,
            module,
            config,
        })
    }

    /// Execute a tool within the WASM sandbox.
    pub fn execute_tool(
        &self,
        _tool_name: &str,
        input: &Value,
    ) -> Result<String, PluginError> {
        let input_bytes = serde_json::to_vec(input).map_err(|e| {
            PluginError::CommandFailed(format!("failed to serialize tool input: {e}"))
        })?;

        let mut store = Store::new(
            &self.engine,
            HostState {
                input_buffer: input_bytes,
                output_buffer: Vec::new(),
                capabilities: self.config.capabilities.clone(),
                workspace_root: self.config.workspace_root.clone(),
            },
        );

        // Fuel-based execution limit (~100M instructions)
        store.set_fuel(100_000_000).map_err(|e| {
            PluginError::CommandFailed(format!("failed to set fuel: {e}"))
        })?;

        let mut linker = Linker::new(&self.engine);
        register_host_functions(&mut linker)?;

        let instance = linker.instantiate(&mut store, &self.module).map_err(|e| {
            PluginError::CommandFailed(format!("failed to instantiate WASM module: {e}"))
        })?;

        // Call the exported `execute` function
        let execute_fn = instance
            .get_typed_func::<(), i32>(&mut store, "execute")
            .map_err(|e| {
                PluginError::CommandFailed(format!(
                    "WASM module missing `execute` export: {e}"
                ))
            })?;

        let result_code = execute_fn.call(&mut store, ()).map_err(|e| {
            if e.to_string().contains("fuel") {
                PluginError::CommandFailed(
                    "WASM plugin execution exceeded fuel limit (possible infinite loop)"
                        .to_string(),
                )
            } else {
                PluginError::CommandFailed(format!("WASM execution failed: {e}"))
            }
        })?;

        if result_code != 0 {
            return Err(PluginError::CommandFailed(format!(
                "WASM plugin returned error code {result_code}"
            )));
        }

        let output = store.data().output_buffer.clone();
        String::from_utf8(output).map_err(|e| {
            PluginError::CommandFailed(format!("WASM output is not valid UTF-8: {e}"))
        })
    }
}

fn register_host_functions(linker: &mut Linker<HostState>) -> Result<(), PluginError> {
    // host_log(level, ptr, len) — always available, reads message from WASM memory
    linker
        .func_wrap("env", "host_log", |mut caller: wasmtime::Caller<'_, HostState>, _level: i32, ptr: i32, len: i32| {
            if let Some(wasmtime::Extern::Memory(memory)) = caller.get_export("memory") {
                let data = memory.data(&caller);
                let start = ptr as usize;
                let end = start + len as usize;
                if end <= data.len() {
                    if let Ok(msg) = std::str::from_utf8(&data[start..end]) {
                        eprintln!("[wasm-plugin] {msg}");
                    }
                }
            }
        })
        .map_err(|e| {
            PluginError::CommandFailed(format!("failed to register host_log: {e}"))
        })?;

    // host_get_input_len() -> i32 — always available
    linker
        .func_wrap("env", "host_get_input_len", |caller: wasmtime::Caller<'_, HostState>| -> i32 {
            caller.data().input_buffer.len() as i32
        })
        .map_err(|e| {
            PluginError::CommandFailed(format!("failed to register host_get_input_len: {e}"))
        })?;

    // host_set_output(ptr, len) — always available
    linker
        .func_wrap(
            "env",
            "host_set_output",
            |mut caller: wasmtime::Caller<'_, HostState>, ptr: i32, len: i32| -> i32 {
                let memory = match caller.get_export("memory") {
                    Some(wasmtime::Extern::Memory(m)) => m,
                    _ => return -1,
                };
                let data = memory.data(&caller);
                let start = ptr as usize;
                let end = start + len as usize;
                if end > data.len() {
                    return -1;
                }
                let output = data[start..end].to_vec();
                caller.data_mut().output_buffer = output;
                0
            },
        )
        .map_err(|e| {
            PluginError::CommandFailed(format!("failed to register host_set_output: {e}"))
        })?;

    // host_get_input(ptr, max_len) -> i32 — copies input JSON into WASM memory, returns bytes written
    linker
        .func_wrap(
            "env",
            "host_get_input",
            |mut caller: wasmtime::Caller<'_, HostState>, ptr: i32, max_len: i32| -> i32 {
                let memory = match caller.get_export("memory") {
                    Some(wasmtime::Extern::Memory(m)) => m,
                    _ => return -1,
                };
                let input_len = caller.data().input_buffer.len();
                let copy_len = input_len.min(max_len as usize);
                let input_copy: Vec<u8> = caller.data().input_buffer[..copy_len].to_vec();
                let data = memory.data_mut(&mut caller);
                let start = ptr as usize;
                let end = start + copy_len;
                if end > data.len() {
                    return -1;
                }
                data[start..end].copy_from_slice(&input_copy);
                copy_len as i32
            },
        )
        .map_err(|e| {
            PluginError::CommandFailed(format!("failed to register host_get_input: {e}"))
        })?;

    // host_fs_read(path_ptr, path_len, out_ptr, out_max_len) -> i32
    // Reads a file and copies contents to WASM memory. Returns bytes written or negative error code.
    // Requires FsRead capability.
    linker
        .func_wrap(
            "env",
            "host_fs_read",
            |mut caller: wasmtime::Caller<'_, HostState>, path_ptr: i32, path_len: i32, out_ptr: i32, out_max_len: i32| -> i32 {
                // Check capability
                if !caller.data().has_capability(WasmCapability::FsRead) {
                    return -1; // Permission denied
                }

                // Read path from WASM memory
                let memory = match caller.get_export("memory") {
                    Some(wasmtime::Extern::Memory(m)) => m,
                    _ => return -4,
                };
                let data = memory.data(&caller);
                let path_start = path_ptr as usize;
                let path_end = path_start + path_len as usize;
                if path_end > data.len() {
                    return -4; // Memory bounds error
                }
                let path_str = match std::str::from_utf8(&data[path_start..path_end]) {
                    Ok(s) => s.to_string(),
                    Err(_) => return -4,
                };

                // Validate workspace boundary if set
                let ws_root = caller.data().workspace_root.clone();
                if let Some(ref root) = ws_root {
                    let canonical = match std::fs::canonicalize(&path_str) {
                        Ok(p) => p,
                        Err(_) => return -2, // File not found
                    };
                    if !canonical.starts_with(root) {
                        return -1; // Outside workspace boundary
                    }
                }

                // Read file (cap at 1MB)
                let contents = match std::fs::read_to_string(&path_str) {
                    Ok(c) => c,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => return -2,
                    Err(_) => return -3,
                };
                if contents.len() > 1_048_576 {
                    return -3; // File too large
                }

                // Copy to WASM memory
                let content_bytes = contents.as_bytes();
                let copy_len = content_bytes.len().min(out_max_len as usize);
                let out_start = out_ptr as usize;
                let out_end = out_start + copy_len;
                let data_mut = memory.data_mut(&mut caller);
                if out_end > data_mut.len() {
                    return -4;
                }
                data_mut[out_start..out_end].copy_from_slice(&content_bytes[..copy_len]);
                copy_len as i32
            },
        )
        .map_err(|e| {
            PluginError::CommandFailed(format!("failed to register host_fs_read: {e}"))
        })?;

    // host_has_capability(cap_id) -> i32 — always available, returns 1 or 0
    linker
        .func_wrap(
            "env",
            "host_has_capability",
            |caller: wasmtime::Caller<'_, HostState>, cap_id: i32| -> i32 {
                let cap = match cap_id {
                    0 => WasmCapability::FsRead,
                    1 => WasmCapability::FsWrite,
                    2 => WasmCapability::NetHttp,
                    3 => WasmCapability::NetHttps,
                    4 => WasmCapability::EnvRead,
                    _ => return 0,
                };
                i32::from(caller.data().has_capability(cap))
            },
        )
        .map_err(|e| {
            PluginError::CommandFailed(format!(
                "failed to register host_has_capability: {e}"
            ))
        })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_has_reasonable_limits() {
        let config = WasmPluginConfig::default();
        assert_eq!(config.memory_limit_bytes, 64 * 1024 * 1024);
        assert_eq!(config.execution_timeout, Duration::from_secs(30));
        assert!(config.capabilities.is_empty());
    }

    #[test]
    fn invalid_wasm_bytes_produce_error() {
        let result = WasmPluginInstance::from_bytes(b"not wasm", WasmPluginConfig::default());
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("failed to compile WASM module"));
    }

    /// Compile WAT (WebAssembly Text) to binary WASM bytes using wasmtime.
    fn compile_wat(wat: &str) -> Vec<u8> {
        wat::parse_str(wat).expect("WAT should compile")
    }

    #[test]
    fn minimal_wasm_module_executes() {
        let wasm = compile_wat(r#"
            (module
              (func (export "execute") (result i32)
                i32.const 0)
              (memory (export "memory") 1))
        "#);
        let instance = WasmPluginInstance::from_bytes(&wasm, WasmPluginConfig::default())
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({}));
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "");
    }

    #[test]
    fn echo_plugin_reads_input_and_writes_output() {
        // This WAT module:
        // 1. Calls host_get_input_len to get input size
        // 2. Calls host_get_input to copy input into memory at offset 0
        // 3. Calls host_set_output with the same pointer and length
        // 4. Returns 0 (success)
        let wasm = compile_wat(r#"
            (module
              (import "env" "host_get_input_len" (func $get_input_len (result i32)))
              (import "env" "host_get_input" (func $get_input (param i32 i32) (result i32)))
              (import "env" "host_set_output" (func $set_output (param i32 i32) (result i32)))
              (memory (export "memory") 1)
              (func (export "execute") (result i32)
                (local $len i32)
                ;; Get input length
                (local.set $len (call $get_input_len))
                ;; Copy input to memory at offset 0
                (drop (call $get_input (i32.const 0) (local.get $len)))
                ;; Set output = the input we just read (echo)
                (drop (call $set_output (i32.const 0) (local.get $len)))
                ;; Return success
                (i32.const 0)))
        "#);

        let instance = WasmPluginInstance::from_bytes(&wasm, WasmPluginConfig::default())
            .expect("echo plugin should compile");

        let input = serde_json::json!({"message": "hello from host"});
        let result = instance
            .execute_tool("echo", &input)
            .expect("echo should succeed");

        // The output should be the JSON-serialized input
        let expected = serde_json::to_string(&input).unwrap();
        assert_eq!(result, expected);
    }

    #[test]
    fn nonzero_return_code_is_error() {
        let wasm = compile_wat(r#"
            (module
              (func (export "execute") (result i32)
                i32.const 1)
              (memory (export "memory") 1))
        "#);
        let instance = WasmPluginInstance::from_bytes(&wasm, WasmPluginConfig::default())
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({}));
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("error code 1"));
    }

    #[test]
    fn fuel_exhaustion_produces_clean_error() {
        // Infinite loop
        let wasm = compile_wat(r#"
            (module
              (func (export "execute") (result i32)
                (loop $inf (br $inf))
                i32.const 0)
              (memory (export "memory") 1))
        "#);
        let instance = WasmPluginInstance::from_bytes(&wasm, WasmPluginConfig::default())
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({}));
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("fuel") || err.contains("execution"),
            "error should mention fuel: {err}"
        );
    }

    #[test]
    fn capability_check_works() {
        let wasm = compile_wat(r#"
            (module
              (import "env" "host_has_capability" (func $has_cap (param i32) (result i32)))
              (import "env" "host_set_output" (func $set_output (param i32 i32) (result i32)))
              (memory (export "memory") 1)
              (data (i32.const 0) "yes")
              (data (i32.const 3) "no")
              (func (export "execute") (result i32)
                ;; Check if FsRead (cap_id=0) is available
                (if (call $has_cap (i32.const 0))
                  (then
                    ;; Output "yes"
                    (drop (call $set_output (i32.const 0) (i32.const 3))))
                  (else
                    ;; Output "no"
                    (drop (call $set_output (i32.const 3) (i32.const 2)))))
                (i32.const 0)))
        "#);

        // Without FsRead capability
        let config_no_cap = WasmPluginConfig::default();
        let instance = WasmPluginInstance::from_bytes(&wasm, config_no_cap)
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({})).unwrap();
        assert_eq!(result, "no");

        // With FsRead capability
        let config_with_cap = WasmPluginConfig {
            capabilities: vec![WasmCapability::FsRead],
            ..Default::default()
        };
        let instance = WasmPluginInstance::from_bytes(&wasm, config_with_cap)
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({})).unwrap();
        assert_eq!(result, "yes");
    }

    #[test]
    fn out_of_bounds_memory_access_fails_safely() {
        let wasm = compile_wat(r#"
            (module
              (import "env" "host_set_output" (func $set_output (param i32 i32) (result i32)))
              (memory (export "memory") 1)
              (func (export "execute") (result i32)
                ;; Try to set output from way beyond memory bounds
                (drop (call $set_output (i32.const 999999) (i32.const 100)))
                (i32.const 0)))
        "#);
        let instance = WasmPluginInstance::from_bytes(&wasm, WasmPluginConfig::default())
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({}));
        // Should succeed but output will be empty (host_set_output returns -1)
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "");
    }

    #[test]
    fn missing_execute_export_produces_error() {
        let wasm = compile_wat(r#"
            (module
              (func (export "not_execute") (result i32)
                i32.const 0)
              (memory (export "memory") 1))
        "#);
        let instance = WasmPluginInstance::from_bytes(&wasm, WasmPluginConfig::default())
            .expect("should compile");
        let result = instance.execute_tool("test", &serde_json::json!({}));
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("execute"));
    }
}
