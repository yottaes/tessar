//! Which `tessar` MCP server Codex has registered, read from its own file,
//! `<codex home>/config.toml` (`$CODEX_HOME`, else `~/.codex`). Setup reads
//! the file instead of asking `codex mcp list` or `get`, so that nothing can
//! connect to or start the server.
//!
//! The file is only ever read; changes go through `codex mcp add`. The entry
//! is `[mcp_servers.tessar]` as a table or as an inline table, and so is its
//! `env`.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use toml_edit::{Document, Item};

use super::SERVER;
use super::registry::is_setup_of;

/// A registered server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Entry {
    /// `None` for a server that is not a local command (a `url`).
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// The names of the other keys of the entry (`startup_timeout_sec`,
    /// `enabled`, `cwd`, ...): `codex mcp add` drops them.
    pub other_keys: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Lookup {
    /// The file could not be read or understood.
    Unknown(String),
    /// No file, or no `tessar` in it.
    Absent,
    Found(Entry),
}

impl Entry {
    /// Registered as `<exe> mcp`.
    pub fn is_setup_of(&self, exe: &Path) -> bool {
        self.command
            .as_deref()
            .is_some_and(|command| is_setup_of(command, &self.args, exe))
    }
}

/// `` `command args` ``, as the user would type it.
pub(super) fn invocation(command: &str, args: &[String]) -> String {
    let words: Vec<&str> = std::iter::once(command)
        .chain(args.iter().map(String::as_str))
        .collect();
    format!("`{}`", words.join(" "))
}

/// What to do by hand to an existing entry that `codex mcp add` must not
/// replace (or that cannot be): change the two keys, keep the rest.
pub(super) fn edit_by_hand(config: &Path, exe: &str) -> String {
    format!(
        "In {} set `command = {}` and `args = [\"mcp\"]` in the existing \
         `[mcp_servers.{SERVER}]` entry, and keep the rest.",
        config.display(),
        toml_string(exe)
    )
}

pub(super) fn read(path: &Path) -> Lookup {
    let shown = path.display();
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        // Codex has never been configured: nothing is registered.
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Lookup::Absent,
        Err(e) => return Lookup::Unknown(format!("cannot read {shown}: {e}")),
    };
    let doc = match Document::parse(text.as_str()) {
        Ok(doc) => doc,
        Err(e) => return Lookup::Unknown(format!("{shown} is not valid TOML ({})", e.message())),
    };
    let unknown = || {
        Lookup::Unknown(format!(
            "the `{SERVER}` entry in {shown} has a shape I do not know"
        ))
    };
    let Some(servers) = doc.as_table().get("mcp_servers") else {
        return Lookup::Absent;
    };
    let Some(servers) = servers.as_table_like() else {
        return Lookup::Unknown(format!("`mcp_servers` in {shown} is not a table"));
    };
    let Some(server) = servers.get(SERVER) else {
        return Lookup::Absent;
    };
    match parse(server) {
        Some(entry) => Lookup::Found(entry),
        None => unknown(),
    }
}

fn parse(server: &Item) -> Option<Entry> {
    let server = server.as_table_like()?;
    let command = match server.get("command") {
        Some(item) => Some(item.as_str()?.to_owned()),
        None => None,
    };
    let args = match server.get("args") {
        None => Vec::new(),
        Some(item) => item
            .as_array()?
            .iter()
            .map(|v| v.as_str().map(str::to_owned))
            .collect::<Option<_>>()?,
    };
    let env = match server.get("env") {
        None => Vec::new(),
        Some(item) => item
            .as_table_like()?
            .iter()
            .map(|(k, v)| v.as_str().map(|v| (k.to_owned(), v.to_owned())))
            .collect::<Option<Vec<_>>>()?,
    };
    // A name that `--env NAME=VALUE` cannot carry: the entry is not understood.
    if env
        .iter()
        .any(|(k, _)| k.trim().is_empty() || k.contains('=') || k.starts_with('-'))
    {
        return None;
    }
    let other_keys = server
        .iter()
        .map(|(k, _)| k)
        .filter(|k| !matches!(*k, "command" | "args" | "env"))
        .map(str::to_owned)
        .collect();
    Some(Entry {
        command,
        args,
        env,
        other_keys,
    })
}

/// The entry to paste into `config.toml` for `<exe> mcp`.
pub(super) fn toml_entry(exe: &str) -> String {
    format!(
        "[mcp_servers.{SERVER}]\ncommand = {}\nargs = [\"mcp\"]",
        toml_string(exe)
    )
}

/// `text` as a TOML basic string.
fn toml_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04X}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup(text: &str) -> Lookup {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, text).unwrap();
        read(&path)
    }

    fn entry(lookup: Lookup) -> Entry {
        match lookup {
            Lookup::Found(entry) => entry,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_table_and_an_inline_table_read_alike() {
        let table = entry(lookup(
            "model = \"x\"\n\n[mcp_servers.tessar]\ncommand = \"/p/tessar\"\nargs = [\"mcp\"]\n\n\
             [mcp_servers.tessar.env]\nK = \"V\"\n",
        ));
        let inline = entry(lookup(
            "[mcp_servers]\ntessar = { command = \"/p/tessar\", args = [\"mcp\"], \
             env = { K = \"V\" } }\n",
        ));
        assert_eq!(table, inline);
        assert_eq!(table.command.as_deref(), Some("/p/tessar"));
        assert_eq!(table.env, [("K".to_owned(), "V".to_owned())]);
        assert!(table.other_keys.is_empty());
    }

    #[test]
    fn other_keys_are_named() {
        let e = entry(lookup(
            "[mcp_servers.tessar]\ncommand = \"/p/t\"\nargs = [\"mcp\"]\n\
             startup_timeout_sec = 30\nenabled = true\n",
        ));
        assert_eq!(e.other_keys, ["startup_timeout_sec", "enabled"]);
    }

    #[test]
    fn missing_file_or_entry_is_absent() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read(&dir.path().join("config.toml")), Lookup::Absent);
        assert_eq!(lookup("model = \"x\"\n"), Lookup::Absent);
        assert_eq!(
            lookup("[mcp_servers.other]\ncommand = \"x\"\n"),
            Lookup::Absent
        );
    }

    #[test]
    fn a_url_server_has_no_command() {
        let e = entry(lookup("[mcp_servers.tessar]\nurl = \"https://x.test\"\n"));
        assert_eq!(e.command, None);
        assert_eq!(e.other_keys, ["url"]);
        assert!(!e.is_setup_of(Path::new("/p/tessar")));
    }

    #[test]
    fn what_is_not_understood_is_unknown() {
        for text in [
            "not toml [",
            "mcp_servers = 3\n",
            "[mcp_servers]\ntessar = \"x\"\n",
            "[mcp_servers.tessar]\ncommand = 3\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\nargs = [1]\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\nargs = \"mcp\"\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\n[mcp_servers.tessar.env]\nK = 1\n",
            "[[mcp_servers.tessar]]\ncommand = \"x\"\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\nenv = { \"\" = \"v\" }\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\nenv = { \" \" = \"v\" }\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\nenv = { \"A=B\" = \"v\" }\n",
            "[mcp_servers.tessar]\ncommand = \"x\"\nenv = { \"-A\" = \"v\" }\n",
        ] {
            assert!(matches!(lookup(text), Lookup::Unknown(_)), "{text}");
        }
    }

    #[test]
    fn dotted_keys_an_empty_file_and_bytes_that_are_not_text() {
        let e = entry(lookup(
            "mcp_servers.tessar.command = \"/p/tessar\"\nmcp_servers.tessar.args = [\"mcp\"]\n",
        ));
        assert_eq!(e.command.as_deref(), Some("/p/tessar"));
        assert_eq!(lookup(""), Lookup::Absent);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        fs::write(&path, [0xff, 0xfe, b'=']).unwrap();
        assert!(matches!(read(&path), Lookup::Unknown(_)));
    }

    #[test]
    fn the_pasted_entry_is_valid_toml() {
        for exe in [
            "/p/tessar",
            "/with space/\"q\"\\back/tessar",
            "/odd\u{1}\u{7f}\ttab\nnew/tessar",
            "C:\\Users\\me\\tessar.exe",
        ] {
            let text = toml_entry(exe);
            let doc = Document::parse(text.as_str()).unwrap();
            let table = &doc.as_table()["mcp_servers"][SERVER];
            assert_eq!(table["command"].as_str(), Some(exe), "{text}");
            let args = table["args"].as_array().unwrap();
            assert_eq!(args.len(), 1);
            assert_eq!(args.get(0).and_then(|a| a.as_str()), Some("mcp"));
            let by_hand = edit_by_hand(Path::new("/c/config.toml"), exe);
            assert!(by_hand.contains(&format!("command = {}", toml_string(exe))));
        }
    }
}
