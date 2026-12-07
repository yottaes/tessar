//! `tessar setup`: the steps a new user does by hand, in this order.
//!
//! 1. the embedding model and its tokenizer into `<home>/models/`,
//! 2. the MCP server registered with Claude Code (user scope),
//! 3. the hooks of `tessar hook config` merged into `settings.json`,
//! 4. the same two for Codex, when its home exists: the server registered
//!    through `codex mcp add`, the hooks of `tessar hook config --codex`
//!    merged into `hooks.json`.
//!
//! Every step is idempotent and ends with one line: done, in place, would
//! (a dry run), skipped or failed. The outside world is behind three small
//! seams ([`Fetcher`], [`Runner`], [`Prompt`]) and the paths in [`Plan`], so
//! the logic runs in tests without a network, a `claude` or a real home.
//! Nothing here opens the journal or starts the daemon, and `claude` and
//! `codex` are run only to add a registration (or, for `claude`, to remove
//! one). Neither is asked `mcp get` or `list`: `claude mcp get` connects to
//! the servers and would start `tessar mcp`, and for Codex the registration
//! is read from `config.toml` instead, so that nothing can connect to the
//! server. Codex does not run a new or changed hook until the user trusts it
//! with `/hooks`, which setup cannot do: it says so at the end.

use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};

use crate::hook::{codex_config_snippet, config_snippet, shell_word};
use crate::private;
use registry::{Lookup, Registration};

mod codex;
mod registry;
mod settings;

/// Both files are pinned to a commit of their Hugging Face repository, not to
/// `main`, so that a push upstream cannot break this version. The hashes are
/// those of exactly these files (the model's is the upstream's LFS SHA-256).
const MODEL_URL: &str = "https://huggingface.co/MongoDB/voyage-4-nano-GGUF/resolve/03547551689253732502486d62de4cd0970d6564/voyage-4-nano-Q8_0.gguf";
const MODEL_SHA256: &str = "c6ed6cc898d50ae1a4492809affadc6c0d023f8ac05c07a37abe20c563152560";
const MODEL_SIZE: u64 = 374_128_832;
const TOKENIZER_URL: &str = "https://huggingface.co/MongoDB/voyage-4-nano/resolve/5fb34e870f49f19e79c94d5e118f5ee730133279/tokenizer.json";
const TOKENIZER_SHA256: &str = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539";
const TOKENIZER_SIZE: u64 = 7_031_645;

/// The name the MCP server is registered under.
const SERVER: &str = "tessar";

// ---- seams ---------------------------------------------------------------

/// Why a download did not happen.
#[derive(Debug, PartialEq, Eq)]
pub enum FetchError {
    /// There is no `curl` to run.
    NoCurl,
    Failed(String),
}

/// Downloads `url` into the file `dest`.
pub trait Fetcher {
    fn fetch(&self, url: &str, dest: &Path) -> Result<(), FetchError>;
}

/// What a finished command printed.
#[derive(Debug, Clone, Default)]
pub struct CmdOutput {
    pub success: bool,
    pub stdout: String,
    pub stderr: String,
}

/// Why a command did not run.
#[derive(Debug, PartialEq, Eq)]
pub enum RunError {
    NotFound,
    Other(String),
}

/// Runs an external program to completion.
pub trait Runner {
    fn run(&self, program: &str, args: &[&str]) -> Result<CmdOutput, RunError>;
}

/// Asks the user a yes/no question; the default answer is no.
pub trait Prompt {
    fn confirm(&mut self, question: &str) -> bool;
}

/// `curl -L --fail` into the destination file: https only (also across
/// redirects), three retries, and a progress bar when stderr is a terminal.
pub struct Curl;

impl Fetcher for Curl {
    fn fetch(&self, url: &str, dest: &Path) -> Result<(), FetchError> {
        let mut curl = Command::new("curl");
        curl.args(["--location", "--fail", "--show-error"])
            .args(["--proto", "=https", "--proto-redir", "=https"])
            .args(["--retry", "3"])
            .arg(if io::stderr().is_terminal() {
                "--progress-bar"
            } else {
                "--silent"
            })
            .arg("--output")
            .arg(dest)
            .arg(url)
            .stdin(Stdio::null());
        match curl.status() {
            Ok(s) if s.success() => Ok(()),
            Ok(s) => Err(FetchError::Failed(format!("curl exited with {s}"))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(FetchError::NoCurl),
            Err(e) => Err(FetchError::Failed(format!("cannot run curl: {e}"))),
        }
    }
}

/// Real child processes.
pub struct System;

impl Runner for System {
    fn run(&self, program: &str, args: &[&str]) -> Result<CmdOutput, RunError> {
        match Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .output()
        {
            Ok(o) => Ok(CmdOutput {
                success: o.status.success(),
                stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
            }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(RunError::NotFound),
            Err(e) => Err(RunError::Other(e.to_string())),
        }
    }
}

/// The user at the terminal. Without a terminal the answer is no, unless
/// `yes` says otherwise.
pub struct Terminal {
    pub yes: bool,
}

impl Prompt for Terminal {
    fn confirm(&mut self, question: &str) -> bool {
        if self.yes {
            return true;
        }
        if !io::stdin().is_terminal() {
            return false;
        }
        print!("{question} [y/N] ");
        let _ = io::stdout().flush();
        let mut answer = String::new();
        if io::stdin().lock().read_line(&mut answer).is_err() {
            return false;
        }
        matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
    }
}

// ---- plan and options ----------------------------------------------------

/// Which steps to run and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    pub dry_run: bool,
    pub models: bool,
    pub mcp: bool,
    pub hooks: bool,
    /// Set up Claude Code (MCP and hooks, as far as those are on).
    pub claude: bool,
    /// Set up Codex (MCP and hooks, as far as those are on).
    pub codex: bool,
    pub allow_unverified: bool,
}

/// A file the embedder needs.
#[derive(Debug, Clone)]
pub struct ModelFile {
    pub label: &'static str,
    pub url: String,
    pub dest: PathBuf,
    /// Lower-case hex SHA-256 of the file.
    pub sha256: String,
    /// Its size in bytes, for the line printed before the download.
    pub size: u64,
    /// The environment variable that points the loader elsewhere, with its
    /// value when it is set.
    pub env: (&'static str, Option<PathBuf>),
}

/// Where everything is.
#[derive(Debug, Clone)]
pub struct Plan {
    pub home: PathBuf,
    /// The running binary, resolved.
    pub exe: PathBuf,
    /// `settings.json` of Claude Code.
    pub settings: PathBuf,
    /// `.claude.json` of Claude Code, where it keeps the MCP servers (read only).
    pub claude_json: PathBuf,
    /// The directory `claude` would treat as the project.
    pub cwd: PathBuf,
    /// What `~` and `$HOME` mean in a hook command.
    pub user_home: Option<PathBuf>,
    /// Codex's home (`$CODEX_HOME`, else `~/.codex`) when it is a directory.
    pub codex_home: Option<PathBuf>,
    /// Where Codex's home was looked for, for the message when it is not there.
    pub codex_looked_at: PathBuf,
    pub files: Vec<ModelFile>,
    pub now: DateTime<Utc>,
}

impl Plan {
    /// The plan for this machine. `env` reads an environment variable.
    pub fn system(
        home: &Path,
        exe: PathBuf,
        cwd: PathBuf,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Plan, String> {
        let non_empty = |name: &str| env(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        let user_home = non_empty("HOME");
        let hook_home = user_home.clone();
        // Claude Code keeps `.claude.json` inside CLAUDE_CONFIG_DIR when it
        // is set, else beside `~/.claude`.
        let (settings, claude_json) = match non_empty("CLAUDE_CONFIG_DIR") {
            Some(dir) => (dir.join("settings.json"), dir.join(".claude.json")),
            None => {
                let user_home = user_home.ok_or("HOME is not set, so ~/.claude cannot be found")?;
                (
                    user_home.join(".claude").join("settings.json"),
                    user_home.join(".claude.json"),
                )
            }
        };
        let codex_looked_at = non_empty("CODEX_HOME")
            .or_else(|| hook_home.as_ref().map(|h| h.join(".codex")))
            .unwrap_or_else(|| PathBuf::from("~/.codex"));
        let models = home.join("models");
        Ok(Plan {
            home: home.to_owned(),
            exe,
            settings,
            claude_json,
            cwd,
            codex_home: codex_looked_at.is_dir().then(|| codex_looked_at.clone()),
            codex_looked_at,
            user_home: hook_home,
            files: vec![
                ModelFile {
                    label: "model",
                    url: MODEL_URL.to_owned(),
                    dest: models.join("voyage-4-nano-Q8_0.gguf"),
                    sha256: MODEL_SHA256.to_owned(),
                    size: MODEL_SIZE,
                    env: ("TESSAR_MODEL", non_empty("TESSAR_MODEL")),
                },
                ModelFile {
                    label: "tokenizer",
                    url: TOKENIZER_URL.to_owned(),
                    dest: models.join("voyage-4-nano").join("tokenizer.json"),
                    sha256: TOKENIZER_SHA256.to_owned(),
                    size: TOKENIZER_SIZE,
                    env: ("TESSAR_TOKENIZER", non_empty("TESSAR_TOKENIZER")),
                },
            ],
            now: Utc::now(),
        })
    }
}

// ---- the run -------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Done,
    InPlace,
    Would,
    /// Not done, and the user has to do it by hand.
    Skipped,
    Failed,
}

impl Status {
    fn word(self) -> &'static str {
        match self {
            Status::Done => "done",
            Status::InPlace => "in place",
            Status::Would => "would",
            Status::Skipped => "skipped",
            Status::Failed => "FAILED",
        }
    }
}

/// How a run ended; the exit code of `tessar setup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Every requested step is done or was already in place: exit 0.
    Complete,
    /// No step failed, but some were left to the user (declined, no terminal
    /// to ask on, no `codex`, an unreadable registration): exit 2, so that a
    /// script does not take an unfinished install for a finished one.
    Incomplete,
    /// A step failed: exit 1.
    Failed,
}

impl Outcome {
    pub fn exit_code(self) -> u8 {
        match self {
            Outcome::Complete => 0,
            Outcome::Failed => 1,
            Outcome::Incomplete => 2,
        }
    }
}

/// Which client the step being run belongs to, for the closing lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Models,
    Claude,
    CodexMcp,
    CodexHooks,
}

/// One run of `tessar setup`.
pub struct Setup<'a> {
    pub plan: &'a Plan,
    pub opts: Options,
    pub fetcher: &'a dyn Fetcher,
    pub runner: &'a dyn Runner,
    pub prompt: &'a mut dyn Prompt,
    pub out: &'a mut dyn Write,
    failed: bool,
    /// A step of the models or of Claude Code failed (not one of Codex's).
    failed_claude: bool,
    section: Section,
    changed_models: bool,
    changed_claude: bool,
    changed_codex: bool,
    /// Codex hooks were added or updated: they need the user's trust.
    changed_codex_hooks: bool,
    pending: bool,
}

impl<'a> Setup<'a> {
    pub fn new(
        plan: &'a Plan,
        opts: Options,
        fetcher: &'a dyn Fetcher,
        runner: &'a dyn Runner,
        prompt: &'a mut dyn Prompt,
        out: &'a mut dyn Write,
    ) -> Self {
        Setup {
            plan,
            opts,
            fetcher,
            runner,
            prompt,
            out,
            failed: false,
            failed_claude: false,
            section: Section::Models,
            changed_models: false,
            changed_claude: false,
            changed_codex: false,
            changed_codex_hooks: false,
            pending: false,
        }
    }

    /// Runs the requested steps.
    pub fn run(&mut self) -> Outcome {
        if self.opts.dry_run {
            self.say("dry run: nothing will be changed");
        }
        if self.opts.models {
            self.say("models");
            let plan = self.plan;
            for file in &plan.files {
                self.model_file(file);
            }
        }
        self.section = Section::Claude;
        if self.opts.mcp && self.opts.claude {
            self.say("MCP server");
            self.mcp();
        }
        if self.opts.hooks && self.opts.claude {
            self.say("hooks");
            self.hooks();
        }
        if self.opts.codex && (self.opts.mcp || self.opts.hooks) {
            self.codex();
        }
        if self.failed {
            self.say("some steps failed: see the lines marked FAILED above.");
        } else if self.pending {
            self.say("some steps were left to you: run the commands printed above, then run");
            self.say("`tessar setup` again to check.");
        }
        if !self.opts.dry_run {
            // New models are loaded by every client this run sets up.
            let codex_set_up = self.opts.codex && self.plan.codex_home.is_some();
            let claude = self.changed_claude || (self.changed_models && self.opts.claude);
            let codex = self.changed_codex || (self.changed_models && codex_set_up);
            // Each client's lines matter even when a step of the other failed.
            if claude && !self.failed_claude {
                self.say("next: restart Claude Code (or run /mcp there to reconnect the server).");
            }
            if codex {
                self.say("next: restart Codex.");
            }
            if self.changed_codex_hooks {
                self.say(
                    "Codex does not run new or changed hooks until you trust them: run /hooks",
                );
                self.say("in Codex and review the tessar hooks.");
            }
            let changed = claude || codex || self.changed_models;
            if !changed && !self.failed && !self.pending {
                self.say("nothing to change: everything requested is already in place.");
            }
        }
        match (self.failed, self.pending) {
            (true, _) => Outcome::Failed,
            (false, true) => Outcome::Incomplete,
            (false, false) => Outcome::Complete,
        }
    }

    fn say(&mut self, text: &str) {
        let _ = writeln!(self.out, "{text}");
    }

    /// One result line; continuation lines of `text` are indented.
    fn report(&mut self, status: Status, label: &str, text: &str) {
        match status {
            Status::Failed => {
                self.failed = true;
                if matches!(self.section, Section::Models | Section::Claude) {
                    self.failed_claude = true;
                }
            }
            Status::Done => match self.section {
                Section::Models => self.changed_models = true,
                Section::Claude => self.changed_claude = true,
                Section::CodexMcp => self.changed_codex = true,
                Section::CodexHooks => {
                    self.changed_codex = true;
                    self.changed_codex_hooks = true;
                }
            },
            Status::Skipped => self.pending = true,
            Status::InPlace | Status::Would => {}
        }
        let mut lines = text.lines();
        let first = lines.next().unwrap_or_default();
        let _ = writeln!(self.out, "  {:<8} {label}: {first}", status.word());
        for line in lines {
            let _ = writeln!(self.out, "           {line}");
        }
    }

    // -- models

    fn model_file(&mut self, file: &ModelFile) {
        let (var, value) = &file.env;
        if let Some(path) = value {
            if path.is_file() {
                let text = format!("taken from {} ({var}); not downloading", path.display());
                self.report(Status::InPlace, file.label, &text);
            } else {
                let text = format!("{var} is {}, which is not a file", path.display());
                self.report(Status::Failed, file.label, &text);
            }
            return;
        }
        if file.dest.is_file() {
            let (status, text) = self.check_existing(file);
            self.report(status, file.label, &text);
            return;
        }
        if self.opts.dry_run {
            let text = format!("download {} to {}", file.url, file.dest.display());
            self.report(Status::Would, file.label, &text);
            return;
        }
        let (status, text) = self.download(file);
        self.report(status, file.label, &text);
    }

    fn check_existing(&self, file: &ModelFile) -> (Status, String) {
        let dest = file.dest.display();
        match sha256_file(&file.dest) {
            Err(e) => (Status::Failed, format!("cannot read {dest}: {e}")),
            Ok(hash) if hash == file.sha256 => (Status::InPlace, format!("{dest}")),
            Ok(hash) if self.opts.allow_unverified => (
                Status::InPlace,
                format!(
                    "{dest} (accepted without verification: its SHA-256 is {hash}, expected {})",
                    file.sha256
                ),
            ),
            Ok(hash) => (
                Status::Failed,
                format!(
                    "{dest} exists but its SHA-256 is {hash}, expected {}; it is left as it is \
                     (it is not the file this version was tested with).\nMove it away to \
                     download the right one, or run again with --allow-unverified to accept it.",
                    file.sha256
                ),
            ),
        }
    }

    fn download(&mut self, file: &ModelFile) -> (Status, String) {
        let manual = manual_download(file);
        let Some(dir) = file.dest.parent() else {
            return (
                Status::Failed,
                format!("{} has no directory", file.dest.display()),
            );
        };
        let prepared = private::create_home(&self.plan.home)
            .and_then(|()| private::create_own_dir_all(&self.plan.home, dir));
        if let Err(e) = prepared {
            return (
                Status::Failed,
                format!("cannot create {}: {e}", dir.display()),
            );
        }
        let name = file
            .dest
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let part = dir.join(format!(".{name}.part"));
        let _ = fs::remove_file(&part);
        let line = format!(
            "  downloading the {} ({} MB) from {}",
            file.label,
            file.size.div_ceil(1_000_000),
            file.url
        );
        self.say(&line);
        let fetcher = self.fetcher;
        if let Err(e) = fetcher.fetch(&file.url, &part) {
            let _ = fs::remove_file(&part);
            return match e {
                FetchError::NoCurl => (
                    Status::Failed,
                    format!("`curl` was not found. Download it by hand:\n{manual}"),
                ),
                FetchError::Failed(why) => (
                    Status::Failed,
                    format!("download failed ({why}). Download it by hand:\n{manual}"),
                ),
            };
        }
        let hash = match sha256_file(&part) {
            Ok(hash) => hash,
            Err(e) => {
                let _ = fs::remove_file(&part);
                return (Status::Failed, format!("cannot read the download: {e}"));
            }
        };
        let verified = hash == file.sha256;
        let (target, note) = if verified {
            (file.dest.clone(), String::new())
        } else if self.opts.allow_unverified {
            (
                file.dest.clone(),
                format!(
                    " (accepted without verification: its SHA-256 is {hash}, expected {})",
                    file.sha256
                ),
            )
        } else {
            (dir.join(format!("{name}.unverified")), String::new())
        };
        if let Ok(f) = fs::File::open(&part) {
            private::tighten_file(&f);
        }
        if let Err(e) = fs::rename(&part, &target) {
            let _ = fs::remove_file(&part);
            return (
                Status::Failed,
                format!("cannot move the download to {}: {e}", target.display()),
            );
        }
        if verified || self.opts.allow_unverified {
            (
                Status::Done,
                format!("downloaded to {}{note}", target.display()),
            )
        } else {
            (
                Status::Failed,
                format!(
                    "the download has SHA-256 {hash}, expected {}; it is not used and is kept \
                     as {}.\nIf you trust it anyway, move it to {} or run again with \
                     --allow-unverified.",
                    file.sha256,
                    target.display(),
                    file.dest.display()
                ),
            )
        }
    }

    // -- MCP

    fn mcp(&mut self) {
        let exe = self.plan.exe.display().to_string();
        let add = format!(
            "claude mcp add --scope user {SERVER} -- {} mcp",
            shell_word(&exe)
        );
        let regs = match registry::read(&self.plan.claude_json, &self.plan.cwd) {
            Lookup::Found(regs) => regs,
            Lookup::Unknown(why) => {
                let text = format!(
                    "cannot tell whether a `{SERVER}` server is registered ({why}).\n\
                     If it is not, register it by hand:\n{add}"
                );
                return self.report(Status::Skipped, SERVER, &text);
            }
        };
        let current = |r: &Registration| r.is_setup_of(&self.plan.exe);
        let user_ok = regs.iter().any(|r| r.scope == "user" && current(r));
        let stale: Vec<&Registration> = regs.iter().filter(|r| !current(r)).collect();
        if user_ok && stale.is_empty() {
            return self.report(Status::InPlace, SERVER, &format!("registered with {exe}"));
        }
        if let Some(r) = stale.iter().find(|r| r.command.is_none()) {
            // It cannot be put back if the replacement fails.
            let text = format!(
                "`{SERVER}` is registered as {}; not replacing that.\nRemove it by hand, then \
                 register this binary:\nclaude {}\n{add}",
                r.describe(),
                r.remove_args().join(" ")
            );
            return self.report(Status::Skipped, SERVER, &text);
        }
        let manual: String = stale
            .iter()
            .map(|r| format!("claude {}\n", r.remove_args().join(" ")))
            .chain((!user_ok).then(|| add.clone()))
            .collect();
        // The new registration keeps the old one's environment (it may hold
        // `TESSAR_HOME`); only the names are ever shown.
        let env: Vec<(String, String)> = stale
            .iter()
            .find(|r| r.scope == "user")
            .or(stale.first())
            .map(|r| r.env.clone())
            .unwrap_or_default();
        let names = env
            .iter()
            .map(|(k, _)| k.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let kept = if env.is_empty() {
            String::new()
        } else {
            format!("the environment variables {names} are kept")
        };
        let manual = if env.is_empty() || user_ok {
            manual
        } else {
            format!(
                "{manual}\n(then give it the environment variables {names} again, with -e NAME=VALUE)"
            )
        };
        let (question, would) = if stale.is_empty() {
            (
                format!("Register the MCP server `{SERVER}` with Claude Code at {exe}?"),
                format!("register it at {exe}"),
            )
        } else {
            let old: Vec<String> = stale.iter().map(|r| r.describe()).collect();
            let note = if kept.is_empty() {
                String::new()
            } else {
                format!(" ({kept})")
            };
            (
                format!(
                    "The MCP server `{SERVER}` is registered as {}. Replace it with {exe}?{note}",
                    old.join(" and ")
                ),
                format!("replace {} with {exe}{note}", old.join(" and ")),
            )
        };
        if self.opts.dry_run {
            return self.report(Status::Would, SERVER, &would);
        }
        if !self.prompt.confirm(&question) {
            let text = format!("not confirmed. To do it by hand:\n{}", manual.trim_end());
            return self.report(Status::Skipped, SERVER, &text);
        }
        match self.register(&stale, user_ok, &env) {
            Ok(()) => {
                let mut text = format!("registered with {exe}");
                if !kept.is_empty() && !user_ok {
                    let _ = write!(text, "\n{kept}");
                }
                self.report(Status::Done, SERVER, &text);
            }
            Err(e) => {
                let text = format!("{e}\nBy hand:\n{}", manual.trim_end());
                self.report(Status::Failed, SERVER, &text);
            }
        }
    }

    /// Replaces the stale registrations: the user-scope one is removed and
    /// added again (and put back if that fails); one in another scope goes
    /// after the new one is in.
    fn register(
        &self,
        stale: &[&Registration],
        user_ok: bool,
        env: &[(String, String)],
    ) -> Result<(), String> {
        let exe = self.plan.exe.display().to_string();
        let mut new_args: Vec<String> = ["mcp", "add", "--scope", "user", SERVER]
            .map(str::to_owned)
            .into();
        for (name, value) in env {
            new_args.extend(["-e".to_owned(), format!("{name}={value}")]);
        }
        new_args.extend(["--".to_owned(), exe, "mcp".to_owned()]);
        let add_new = || self.claude(&new_args);
        let stale_user = stale.iter().find(|r| r.scope == "user");
        if let Some(old) = stale_user {
            self.claude(&old.remove_args())?;
            if let Err(e) = add_new() {
                let back = old.add_args().unwrap_or_default();
                return Err(match self.claude(&back) {
                    Ok(()) => format!("{e}. The previous registration was put back"),
                    Err(why) => format!(
                        "{e}. Putting the previous registration back failed too ({why}); it was {}",
                        old.describe()
                    ),
                });
            }
        } else if !user_ok {
            add_new()?;
        }
        for old in stale.iter().filter(|r| r.scope != "user") {
            self.claude(&old.remove_args())?;
        }
        Ok(())
    }

    fn claude<S: AsRef<str>>(&self, args: &[S]) -> Result<(), String> {
        let args: Vec<&str> = args.iter().map(AsRef::as_ref).collect();
        match self.runner.run("claude", &args) {
            Ok(o) if o.success => Ok(()),
            Ok(o) => Err(format!(
                "`claude {}` failed: {}",
                redacted(&args),
                scrub(o.stderr.trim(), &args)
            )),
            Err(RunError::NotFound) => Err("`claude` was not found on PATH".to_owned()),
            Err(RunError::Other(e)) => Err(format!("cannot run `claude`: {e}")),
        }
    }

    // -- hooks

    fn hooks(&mut self) {
        let plan = self.plan;
        let target = HooksTarget {
            label: "settings.json",
            client: "Claude Code",
            path: &plan.settings,
            snippet: config_snippet(&plan.exe),
            config_command: "tessar hook config",
            kinds: "prompt|session|agent|subagent",
            secrets: true,
        };
        self.hooks_in(&target);
    }

    /// Merges the hooks of `target` into its file.
    fn hooks_in(&mut self, target: &HooksTarget<'_>) {
        let label = target.label;
        let path = match resolve_settings(target.path) {
            Ok(path) => path,
            Err(e) => return self.report(Status::Failed, label, &e),
        };
        let shown = path.display().to_string();
        let manual = format!(
            "Merge the output of `{}` into {shown} by hand.",
            target.config_command
        );
        let original = match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) if e.kind() == io::ErrorKind::NotFound => None,
            Err(e) => {
                return self.report(Status::Failed, label, &format!("cannot read {shown}: {e}"));
            }
        };
        let merged = match settings::merge_for(
            original.as_deref(),
            &target.snippet,
            &self.plan.exe,
            self.plan.user_home.as_deref(),
        ) {
            Ok(merged) => merged,
            Err(why) => {
                let text = format!("{shown}: {why}; it is left untouched.\n{manual}");
                return self.report(Status::Failed, label, &text);
            }
        };
        if !merged.changed() {
            if merged.conflicts.is_empty() {
                let text = format!("the hooks are in {shown}");
                self.report(Status::InPlace, label, &text);
            }
            return self.conflicts(&merged, &shown, target);
        }
        let what = merged.describe();
        let backup = backup_path(&path, self.plan.now);
        if self.opts.dry_run {
            self.report(Status::Would, label, &format!("{what} in {shown}"));
            return self.conflicts(&merged, &shown, target);
        }
        let mut question = format!("{} in {shown}?", capitalise(&what));
        if original.as_deref().is_some_and(|t| !t.trim().is_empty()) {
            let secrets = if target.secrets {
                " (it holds the same secrets as settings.json)"
            } else {
                ""
            };
            let _ = write!(
                question,
                " The old file is kept as {}{secrets}.",
                backup.display()
            );
        }
        if !self.prompt.confirm(&question) {
            let text = format!("not confirmed. To do it by hand:\n{manual}");
            self.report(Status::Skipped, label, &text);
            return self.conflicts(&merged, &shown, target);
        }
        match write_settings(
            &path,
            original.as_deref(),
            &merged.text,
            &backup,
            target.client,
        ) {
            Ok(saved) => {
                let mut text = format!("{what} in {shown}");
                if saved {
                    let _ = write!(text, "\nthe old file is saved as {}", backup.display());
                }
                self.report(Status::Done, label, &text);
            }
            Err(e) => self.report(Status::Failed, label, &format!("{e}\n{manual}")),
        }
        self.conflicts(&merged, &shown, target);
    }

    /// Hooks that look like tessar's but were left alone.
    fn conflicts(&mut self, merged: &settings::Merged, shown: &str, target: &HooksTarget<'_>) {
        if merged.conflicts.is_empty() {
            return;
        }
        let text = format!(
            "in {shown} the tessar hook for {} is in a form I do not rewrite (a wrapper, \
             a redirect, a pipe); it is left as it is and no second one is added.\nMake it \
             `{} hook <{}>` yourself, or remove it and run again.",
            merged.conflicts.join(", "),
            self.plan.exe.display(),
            target.kinds
        );
        self.report(Status::Failed, target.label, &text);
    }

    // -- Codex

    fn codex(&mut self) {
        let plan = self.plan;
        let Some(home) = &plan.codex_home else {
            let looked = plan.codex_looked_at.display();
            if self.opts.claude {
                self.say(&format!(
                    "Codex: no {looked} directory, nothing to set up there."
                ));
            } else {
                let text = format!(
                    "not found at {looked}. Run Codex once to create it, or set CODEX_HOME \
                     to where it lives."
                );
                self.report(Status::Skipped, "Codex", &text);
            }
            return;
        };
        if self.opts.mcp {
            self.say("Codex MCP server");
            self.section = Section::CodexMcp;
            self.codex_mcp(home);
        }
        if self.opts.hooks {
            self.say("Codex hooks");
            self.section = Section::CodexHooks;
            let target = HooksTarget {
                label: "hooks.json",
                client: "Codex",
                path: &home.join("hooks.json"),
                snippet: codex_config_snippet(&plan.exe),
                config_command: "tessar hook config --codex",
                kinds: "prompt|session",
                secrets: false,
            };
            self.hooks_in(&target);
        }
    }

    fn codex_mcp(&mut self, home: &Path) {
        let exe = self.plan.exe.display().to_string();
        let config = home.join("config.toml");
        let add = format!("codex mcp add {SERVER} -- {} mcp", shell_word(&exe));
        let entry = match codex::read(&config) {
            codex::Lookup::Unknown(why) => {
                let text = format!(
                    "cannot tell whether a `{SERVER}` server is registered ({why}).\n\
                     If it is not, register it by hand:\n{add}"
                );
                return self.report(Status::Skipped, SERVER, &text);
            }
            codex::Lookup::Absent => None,
            codex::Lookup::Found(entry) => Some(entry),
        };
        let mut old = None;
        if let Some(entry) = &entry {
            if entry.is_setup_of(&self.plan.exe) {
                return self.report(Status::InPlace, SERVER, &format!("registered with {exe}"));
            }
            let Some(command) = &entry.command else {
                // `codex mcp add` would replace it, and it cannot be put back.
                let text = format!(
                    "`{SERVER}` is registered as a server that is not a local command; not \
                     replacing that.\nRemove it by hand, then register this binary:\n\
                     codex mcp remove {SERVER}\n{add}"
                );
                return self.report(Status::Skipped, SERVER, &text);
            };
            let command = codex::invocation(command, &entry.args);
            if !entry.other_keys.is_empty() {
                // `codex mcp add` replaces the whole entry and drops these.
                let text = format!(
                    "`{SERVER}` is registered as {command} with other settings ({}) that \
                     `codex mcp add` would drop; not replacing it.\n{}",
                    entry.other_keys.join(", "),
                    codex::edit_by_hand(&config, &exe)
                );
                return self.report(Status::Skipped, SERVER, &text);
            }
            old = Some(command);
        }
        // `codex mcp add` replaces the entry in one step, so the old one's
        // environment is given again (it may hold `TESSAR_HOME`); only the
        // names are ever shown.
        let env: &[(String, String)] = entry.as_ref().map_or(&[], |e| &e.env);
        let names = env
            .iter()
            .map(|(k, _)| k.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let kept = if env.is_empty() {
            String::new()
        } else {
            format!("the environment variables {names} are kept")
        };
        let note = if env.is_empty() {
            String::new()
        } else {
            format!(" ({kept})")
        };
        let mut manual = add.clone();
        if !env.is_empty() {
            let _ = write!(
                manual,
                "\n(give it the environment variables {names} again, with --env NAME=VALUE)"
            );
        }
        let (question, would) = match &old {
            None => (
                format!("Register the MCP server `{SERVER}` with Codex at {exe}?"),
                format!("register it at {exe}"),
            ),
            Some(old) => (
                format!(
                    "The MCP server `{SERVER}` is registered with Codex as {old}. Replace it \
                     with {exe}?{note}"
                ),
                format!("replace {old} with {exe}{note}"),
            ),
        };
        if self.opts.dry_run {
            return self.report(Status::Would, SERVER, &would);
        }
        if !self.prompt.confirm(&question) {
            let text = format!("not confirmed. To do it by hand:\n{manual}");
            return self.report(Status::Skipped, SERVER, &text);
        }
        let by_hand = if entry.is_some() {
            codex::edit_by_hand(&config, &exe)
        } else {
            format!(
                "Add this to {}:\n{}",
                config.display(),
                codex::toml_entry(&exe)
            )
        };
        let (status, text) = self.codex_add(&exe, env, &kept, &manual, &by_hand);
        self.report(status, SERVER, &text);
    }

    /// Runs `codex mcp add` with the environment `env` and says how it went.
    fn codex_add(
        &self,
        exe: &str,
        env: &[(String, String)],
        kept: &str,
        manual: &str,
        by_hand: &str,
    ) -> (Status, String) {
        let mut args: Vec<String> = ["mcp", "add", SERVER].map(str::to_owned).into();
        for (name, value) in env {
            args.extend(["--env".to_owned(), format!("{name}={value}")]);
        }
        args.extend(["--".to_owned(), exe.to_owned(), "mcp".to_owned()]);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        match self.runner.run("codex", &args) {
            Ok(o) if o.success => {
                let mut text = format!("registered with {exe}");
                if !kept.is_empty() {
                    let _ = write!(text, "\n{kept}");
                }
                (Status::Done, text)
            }
            Ok(o) => (
                Status::Failed,
                format!(
                    "`codex {}` failed: {}\nBy hand:\n{manual}",
                    redacted(&args),
                    scrub(o.stderr.trim(), &args)
                ),
            ),
            Err(RunError::NotFound) => (
                Status::Skipped,
                format!("`codex` was not found on PATH. {by_hand}"),
            ),
            Err(RunError::Other(e)) => (
                Status::Failed,
                format!("cannot run `codex`: {e}\nBy hand:\n{manual}"),
            ),
        }
    }
}

/// A file of hooks to merge into: where it is and what to say about it.
struct HooksTarget<'t> {
    /// `settings.json` or `hooks.json`, as the result line calls it.
    label: &'static str,
    /// Who else writes the file.
    client: &'static str,
    path: &'t Path,
    /// The hooks wanted, as `tessar hook config` prints them.
    snippet: String,
    /// The command whose output is merged by hand.
    config_command: &'static str,
    /// The hook kinds named when a hook is left alone.
    kinds: &'static str,
    /// Whether the file holds secrets, so that its backup does too.
    secrets: bool,
}

/// The values of every `-e NAME=VALUE` and `--env NAME=VALUE` in `args`.
fn env_values<'a>(args: &[&'a str]) -> Vec<&'a str> {
    args.windows(2)
        .filter(|w| matches!(w[0], "-e" | "--env"))
        .filter_map(|w| w[1].split_once('=').map(|(_, v)| v))
        .filter(|v| !v.is_empty())
        .collect()
}

/// `text`, a command's stderr, without the environment values it was given:
/// a command may echo a rejected argument. The longest value goes first, so
/// that a value that is part of another does not leave the rest of it behind.
fn scrub(text: &str, args: &[&str]) -> String {
    let mut values = env_values(args);
    values.sort_by_key(|v| std::cmp::Reverse(v.len()));
    values
        .into_iter()
        .fold(text.to_owned(), |t, v| t.replace(v, "\u{2026}"))
}

/// The arguments for display: the value of every `-e NAME=VALUE` and
/// `--env NAME=VALUE` is hidden, since it may be a secret.
fn redacted(args: &[&str]) -> String {
    let mut shown = Vec::with_capacity(args.len());
    let mut after_env = false;
    for arg in args {
        shown.push(match (after_env, arg.split_once('=')) {
            (true, Some((name, _))) => format!("{name}=\u{2026}"),
            _ => (*arg).to_owned(),
        });
        after_env = matches!(*arg, "-e" | "--env");
    }
    shown.join(" ")
}

fn capitalise(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

fn manual_download(file: &ModelFile) -> String {
    let dest = file.dest.display().to_string();
    let dir = file
        .dest
        .parent()
        .map(|d| d.display().to_string())
        .unwrap_or_default();
    format!(
        "mkdir -p {} && curl -L --fail -o {} {}",
        shell_word(&dir),
        shell_word(&dest),
        shell_word(&file.url)
    )
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    }))
}

// ---- writing settings.json -----------------------------------------------

/// The file to write: a symlink is followed (a `settings.json` kept in a
/// dotfiles repository stays a link), but a dangling one is not replaced by
/// a regular file.
fn resolve_settings(path: &Path) -> Result<PathBuf, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => path.canonicalize().map_err(|_| {
            format!(
                "{} is a symlink to a file that does not exist; not touching it",
                path.display()
            )
        }),
        _ => Ok(path.to_owned()),
    }
}

/// Where the copy of the old file goes: next to it, named by the UTC time.
fn backup_path(path: &Path, now: DateTime<Utc>) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    path.with_file_name(format!(
        "{name}.tessar-backup-{}",
        now.format("%Y%m%dT%H%M%SZ")
    ))
}

/// Writes `text` over `path`: through a temporary file that is synced and
/// read back, after checking that nobody changed `path` since `original` was
/// read (Claude Code rewrites it too), with a copy of the old content saved
/// at `backup` first. `Ok(true)` when a backup was made.
fn write_settings(
    path: &Path,
    original: Option<&str>,
    text: &str,
    backup: &Path,
    client: &str,
) -> Result<bool, String> {
    let shown = path.display();
    let dir = path
        .parent()
        .ok_or_else(|| format!("{shown} has no directory"))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("{shown} has no name"))?;
    let temp = dir.join(format!("{name}.tessar-tmp"));

    let prepared = write_file(&temp, text, false)
        .map_err(|e| format!("cannot write {}: {e}", temp.display()))
        .and_then(|()| {
            if let Ok(meta) = fs::metadata(path) {
                let _ = fs::set_permissions(&temp, meta.permissions());
            }
            reads_back(&temp, text)
        });
    if let Err(e) = prepared {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    // Lost update: whoever wrote the file in the meantime wins.
    let unchanged = match (fs::read_to_string(path), original) {
        (Ok(now), Some(old)) => now == old,
        (Err(e), None) => e.kind() == io::ErrorKind::NotFound,
        _ => false,
    };
    if !unchanged {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "{} changed while I was waiting ({client} writes it too); nothing was written, \
             run `tessar setup` again",
            path.display()
        ));
    }
    let backed_up = match original.filter(|t| !t.trim().is_empty()) {
        Some(old) => {
            if let Err(e) = write_file(backup, old, true) {
                let _ = fs::remove_file(&temp);
                return Err(format!("cannot write {}: {e}", backup.display()));
            }
            true
        }
        None => false,
    };
    if let Err(e) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(format!("cannot replace {}: {e}", path.display()));
    }
    if let Err(e) = reads_back(path, text) {
        let restored = match original {
            Some(old) => fs::write(path, old).is_ok(),
            None => fs::remove_file(path).is_ok(),
        };
        return Err(if restored {
            format!("{e}; the old content was restored")
        } else {
            format!(
                "{e}; restoring the old content failed too{}",
                if backed_up {
                    format!(": copy {} over it", backup.display())
                } else {
                    String::new()
                }
            )
        });
    }
    Ok(backed_up)
}

/// Creates `path` private and syncs it; with `new` it must not exist.
fn write_file(path: &Path, text: &str, new: bool) -> io::Result<()> {
    let mut options = private::file_options();
    options.write(true);
    if new {
        options.create_new(true);
    } else {
        options.create(true).truncate(true);
    }
    let mut file = options.open(path)?;
    file.write_all(text.as_bytes())?;
    file.sync_all()
}

fn reads_back(path: &Path, expected: &str) -> Result<(), String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("cannot re-read {}: {e}", path.display()))?;
    if text != expected {
        return Err(format!("{} does not read back as written", path.display()));
    }
    // Syntax only: a number like 1e400 elsewhere in the file is not ours to judge.
    serde_json::from_str::<&serde_json::value::RawValue>(&text)
        .map(drop)
        .map_err(|e| format!("{} does not parse after writing: {e}", path.display()))
}

#[cfg(test)]
mod tests;
