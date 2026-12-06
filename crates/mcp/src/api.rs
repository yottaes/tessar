//! The mapping layer: tool requests become core calls, results become text.
//!
//! [`Tessar`] holds a [`Memory`], the two spaces every memory has (`user`
//! and one per repository) and their entity kinds. It knows nothing about
//! MCP: methods take the argument types of [`crate::args`] and return the
//! text the agent reads. `Ok` is a result, `Err` is a tool error the agent
//! should act on (nothing was written).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use tessar_core::clock::Clock;
use tessar_core::model::{
    Cardinality, Ending, EntityId, EntityKindId, Fact, FactBody, FactId, Key, Name, Origin,
    PredicateDef, PredicateId, SpaceId, SpaceKind, TimeSpan, Timestamp, Value, ValueType,
};
use tessar_core::store::{
    BodyDraft, EntityRef, EpisodeDraft, FactDraft, Memory, ObjectDraft, Outcome, PredicateDraft,
    Reason, Recall, Remember, Replacement, StoreError, Update, View, Why,
};
use tessar_core::vocab;

use crate::args::{
    AboutArgs, Entity, ExpandArgs, Fact as FactArgs, FactKind, LessonArgs, RecallArgs, RecallSpace,
    RememberArgs, Space, UpdateArgs, UpdateReason,
};
use crate::lesson;
use crate::when::{Calendar, Tense};
use crate::written::{WriteOutcome, Written, WrittenFact};

/// The entity kinds defined in both spaces.
pub const KINDS: [&str; 8] = [
    "person",
    "place",
    "organization",
    "item",
    "project",
    "event",
    "topic",
    "other",
];

/// Who the facts are attributed to.
const AGENT: &str = "claude-code";

/// The most facts `recall` returns.
const MAX_LIMIT: usize = 50;

/// The most handles `expand` takes.
pub const MAX_EXPAND: usize = 20;

/// How a redacted fact reads.
const REDACTED: &str = "[redacted]";

/// A tool result: the text the agent reads, and the same data as JSON for
/// programs such as the Claude Code hooks: `{"hits": [...]}` for `recall`
/// and `about`, a [`Written`] for the write tools.
#[derive(Debug, Clone)]
pub struct Rendered {
    /// The text, as the tool has always returned it.
    pub text: String,
    /// The hits (`id`, `space`, `recorded`, `text`, `kind`, `similarity`,
    /// `channels` and `current` each), or the written facts.
    pub structured: serde_json::Value,
}

/// The outcome word of a store outcome, as `remember` reports it.
fn outcome_word(outcome: Outcome) -> WriteOutcome {
    match outcome {
        Outcome::Created => WriteOutcome::Created,
        Outcome::Conflicting { .. } => WriteOutcome::Conflicting,
        Outcome::Unchanged => WriteOutcome::Unchanged,
        Outcome::Resolved { .. } => WriteOutcome::Kept,
        Outcome::Closed => WriteOutcome::Closed,
        Outcome::Superseded { .. } => WriteOutcome::Superseded,
    }
}

/// The memory with its two spaces, ready to serve tools.
pub struct Tessar {
    mem: Memory,
    clock: Arc<dyn Clock>,
    user: SpaceId,
    project: SpaceId,
    /// The key of the project entity: the project space's name.
    project_key: Key,
    user_kinds: HashMap<String, EntityKindId>,
    project_kinds: HashMap<String, EntityKindId>,
    /// The calendar dates are shown and read in: the local zone.
    calendar: Calendar,
}

impl Tessar {
    /// Prepares a memory for serving, idempotently: the `user` space, the
    /// project space, the entity kinds in both, the entity `user` and the
    /// starter vocabulary. Reports non-fatal trouble through `warn`.
    pub fn bootstrap(
        mem: Memory,
        clock: Arc<dyn Clock>,
        project_name: &str,
        warn: &dyn Fn(&str),
    ) -> Result<Self, StoreError> {
        let key = |s: &str| Key::new(s).map_err(StoreError::from);
        let user = mem.create_space(key("user")?, SpaceKind::LongTerm, None)?;
        // A repository called "user" must not become the user space.
        let project_key = match project_name.trim().to_lowercase().as_str() {
            "" | "user" => "user-project".to_owned(),
            other => other.to_owned(),
        };
        let project = mem.create_space(key(&project_key)?, SpaceKind::LongTerm, None)?;

        let define_kinds = |space: SpaceId| -> Result<HashMap<String, EntityKindId>, StoreError> {
            KINDS
                .iter()
                .map(|k| {
                    let id = mem.define_kind(space, Name::new(k)?)?;
                    Ok(((*k).to_owned(), id))
                })
                .collect()
        };
        let user_kinds = define_kinds(user)?;
        let project_kinds = define_kinds(project)?;

        mem.create_entity(user_kinds["person"], key("user")?)?;
        let project_key = key(&project_key)?;
        mem.create_entity(project_kinds["project"], project_key.clone())?;
        for draft in vocab::starter() {
            let name = draft.name.as_str().to_owned();
            match mem.define_predicate_unchecked(user, draft) {
                Ok(_) => {}
                Err(StoreError::PredicateConflict { .. }) => warn(&format!(
                    "starter predicate `{name}` was redefined by the user; keeping their definition"
                )),
                Err(e) => return Err(e),
            }
        }
        Ok(Self {
            mem,
            clock,
            user,
            project,
            project_key,
            user_kinds,
            project_kinds,
            calendar: Calendar::Local,
        })
    }

    /// Reads and shows dates in `calendar` instead of the local zone.
    #[must_use]
    pub fn with_calendar(mut self, calendar: Calendar) -> Self {
        self.calendar = calendar;
        self
    }

    /// The project space's name.
    pub fn project_name(&self) -> &str {
        self.project_key.as_str()
    }

    fn space_id(&self, space: Space) -> SpaceId {
        match space {
            Space::User => self.user,
            Space::Project => self.project,
        }
    }

    fn kinds(&self, space: Space) -> &HashMap<String, EntityKindId> {
        match space {
            Space::User => &self.user_kinds,
            Space::Project => &self.project_kinds,
        }
    }

    fn space_name(&self, id: SpaceId) -> String {
        self.mem
            .space(id)
            .map_or_else(|| id.to_string(), |s| s.name.as_str().to_owned())
    }

    // ---- vocabulary ------------------------------------------------

    /// A predicate by name, in the user space first, then the project's.
    fn find_predicate(&self, name: &str) -> Option<PredicateDef> {
        self.mem
            .predicate_named(self.user, name)
            .or_else(|| self.mem.predicate_named(self.project, name))
    }

    /// `name (single|many): description`, one line per canonical predicate.
    pub fn vocabulary_summary(&self) -> String {
        self.mem
            .predicates()
            .iter()
            .map(|p| {
                format!(
                    "{} ({}): {}",
                    p.name,
                    cardinality_word(p.cardinality),
                    p.description
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The `vocabulary` tool: every predicate with its synonyms.
    pub fn vocabulary(&self) -> String {
        let mut out = String::new();
        for p in self.mem.predicates() {
            let _ = write!(
                out,
                "{} ({}): {}",
                p.name,
                cardinality_word(p.cardinality),
                p.description
            );
            let synonyms: Vec<String> = self
                .mem
                .synonyms_of(p.id)
                .iter()
                .map(|s| s.name.to_string())
                .collect();
            if !synonyms.is_empty() {
                let _ = write!(out, " | synonyms: {}", synonyms.join(", "));
            }
            out.push('\n');
        }
        out.pop();
        out
    }

    // ---- lesson ----------------------------------------------------

    /// The `lesson` tool: a statement written through [`Tessar::remember`],
    /// dated today and mentioning the `lessons` topic.
    pub fn lesson(&self, args: LessonArgs) -> Result<String, String> {
        self.lesson_rendered(args).map(|r| r.text)
    }

    /// The `lesson` tool with the written fact as JSON too.
    pub fn lesson_rendered(&self, args: LessonArgs) -> Result<Rendered, String> {
        let trimmed = args.text.trim();
        // An empty text goes on unchanged, so `remember` refuses it the way
        // it refuses an empty statement.
        let text = if trimmed.is_empty() {
            String::new()
        } else {
            let today = self.calendar.ymd(self.clock.now());
            lesson::text(&today, trimmed)
        };
        // The topic lives in the lesson's own space, never wherever an entity
        // of that name happens to exist already.
        let space = args.space.unwrap_or(Space::Project);
        let mut mentions = vec![Entity {
            key: lesson::ENTITY_KEY.to_owned(),
            kind: lesson::ENTITY_KIND.to_owned(),
            space: Some(space),
        }];
        mentions.extend(args.mentions);
        let request = RememberArgs {
            space: Some(space),
            source: None,
            facts: vec![FactArgs {
                kind: FactKind::Statement,
                text: Some(text),
                when: None,
                subject: None,
                predicate: None,
                value: None,
                single: None,
                predicate_description: None,
                synonym_of: None,
                force_new_predicate: None,
                mentions,
            }],
        };
        // Same checks and report as `remember`, which names itself in its errors.
        self.remember_rendered(request)
            .map_err(|e| e.replace("`remember`", "`lesson`").replace("fact 1: ", ""))
    }

    // ---- remember --------------------------------------------------

    /// The `remember` tool.
    pub fn remember(&self, args: RememberArgs) -> Result<String, String> {
        self.remember_rendered(args).map(|r| r.text)
    }

    /// The `remember` tool with the written facts as JSON too.
    pub fn remember_rendered(&self, args: RememberArgs) -> Result<Rendered, String> {
        let space = args.space.unwrap_or(Space::Project);
        if args.facts.is_empty() {
            return Err("`facts` is empty: nothing to remember".to_owned());
        }
        // Phase 1: check everything that can be checked without writing.
        let mut plan = Plan::default();
        let mut pending = Vec::new();
        let mut problems = Vec::new();
        for (i, fact) in args.facts.iter().enumerate() {
            match self.draft(fact, space, i, &mut plan) {
                Ok(p) => pending.push(p),
                Err(found) => {
                    problems.extend(found.into_iter().map(|p| format!("fact {}: {p}", i + 1)));
                }
            }
        }
        if !problems.is_empty() {
            return Err(format!(
                "Nothing was written, no predicates either. Fix these and call `remember` again:\n- {}",
                problems.join("\n- ")
            ));
        }

        // Phase 2: define the new predicates. Memory checks a new predicate
        // for near-duplicates only while defining it, so a problem found
        // here may follow predicates that are already defined; they stay.
        let mut ids = Vec::new();
        let mut kept: Vec<String> = Vec::new();
        for new in &plan.news {
            match self.define_new(new) {
                Ok(id) => {
                    ids.push(id);
                    kept.push(format!("`{}`", new.name));
                }
                Err(message) => {
                    let which: Vec<String> =
                        new.facts.iter().map(|i| (i + 1).to_string()).collect();
                    problems.push(format!("fact {}: {message}", which.join(", ")));
                }
            }
        }
        let kept_note = if kept.is_empty() {
            String::new()
        } else {
            format!(
                "\nPredicates defined and kept: {}. They are part of the vocabulary now.",
                kept.join(", ")
            )
        };
        if !problems.is_empty() {
            return Err(format!(
                "No facts were written. Fix these and call `remember` again:\n- {}{kept_note}",
                problems.join("\n- ")
            ));
        }

        // Phase 3: one transaction for the facts.
        let drafts: Vec<FactDraft> = pending.into_iter().map(|p| p.into_draft(&ids)).collect();
        let episode = args
            .source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|text| EpisodeDraft {
                text: text.to_owned(),
                at: None,
                source: agent_key(),
            });
        let request = Remember {
            space: self.space_id(space),
            origin: Origin::Asserted { by: agent_key() },
            episode,
            facts: drafts,
        };
        let done = self.mem.remember(request).map_err(|e| {
            format!(
                "No facts were written. {}{kept_note}",
                self.store_message(&e)
            )
        })?;

        let now = self.clock.now();
        let space_name = self.space_name(self.space_id(space));
        let mut out = format!(
            "Remembered {} fact(s) in space `{space_name}`:",
            done.facts.len(),
        );
        let mut written = Written {
            space: space_name,
            facts: Vec::with_capacity(done.facts.len()),
        };
        for (i, recorded) in done.facts.iter().enumerate() {
            let line = self
                .mem
                .fact(recorded.fact)
                .map_or_else(String::new, |f| self.line(&f, now, true, None));
            let mut fact = WrittenFact::new(
                Some(recorded.fact.to_string()),
                outcome_word(recorded.outcome),
            );
            let (verb, note) = match recorded.outcome {
                Outcome::Created => (fact.outcome.word().to_owned(), String::new()),
                Outcome::Conflicting { current } => {
                    fact.conflicts_with = Some(current.to_string());
                    (
                        fact.outcome.word().to_owned(),
                        format!(
                            " (an inferred value recorded beside the asserted current value {current}; it did not replace it)"
                        ),
                    )
                }
                Outcome::Unchanged => (
                    format!("{} (already known)", fact.outcome.word()),
                    String::new(),
                ),
                Outcome::Resolved { closed, others } => {
                    fact.closed = Some(closed.to_string());
                    fact.closed_others = (others > 0).then_some(others);
                    (
                        format!("{} (already known)", fact.outcome.word()),
                        self.resolved_note(closed, others),
                    )
                }
                Outcome::Closed => (fact.outcome.word().to_owned(), String::new()),
                Outcome::Superseded { previous } => {
                    fact.previous = Some(previous.to_string());
                    let was = self.mem.fact(previous).map_or_else(String::new, |p| {
                        format!(
                            " (was: {}, recorded {})",
                            self.value_of(&p.body),
                            self.calendar.ymd(p.recorded_at)
                        )
                    });
                    (format!("{}{was}", fact.outcome.word()), String::new())
                }
            };
            written.facts.push(fact);
            let _ = write!(out, "\n{}. {verb}: {line}{note}", i + 1);
        }
        Ok(Rendered {
            text: out,
            structured: written.to_value(),
        })
    }

    /// Checks one fact of the request and prepares it, or lists what is
    /// wrong. Writes nothing: a new predicate is added to `plan`.
    fn draft(
        &self,
        f: &FactArgs,
        space: Space,
        index: usize,
        plan: &mut Plan,
    ) -> Result<Pending, Vec<String>> {
        let mut problems = Vec::new();
        let text = f
            .text
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned);
        let when = match f.when.as_deref().map(str::trim).filter(|w| !w.is_empty()) {
            Some(w) => ok(
                &mut problems,
                self.calendar
                    .parse_when(w)
                    .map_err(|e| format!("`when`: {e}")),
            ),
            None => None,
        };
        let mut mentions: Vec<EntityRef> = f
            .mentions
            .iter()
            .filter_map(|e| ok(&mut problems, self.resolve(e, space)))
            .collect();

        let subject_ref = f
            .subject
            .as_ref()
            .and_then(|s| ok(&mut problems, self.resolve(s, space)));
        // The fact is about the person (user space) or the project (project
        // space) even when the agent does not say so.
        let own = self.own_entity(space);
        if subject_ref.as_ref() != Some(&own) && !mentions.contains(&own) {
            mentions.push(own);
        }

        let body = match f.kind {
            FactKind::Statement => {
                if let Some(r) = subject_ref
                    && !mentions.contains(&r)
                {
                    mentions.push(r);
                }
                match &text {
                    Some(text) => Some(PendingBody::Ready(BodyDraft::Statement {
                        text: text.clone(),
                        when,
                    })),
                    None => ok(&mut problems, Err("a statement needs `text`".to_owned())),
                }
            }
            FactKind::Event => {
                if let Some(r) = subject_ref {
                    mentions.retain(|m| m != &r);
                    mentions.insert(0, r);
                }
                match (&text, when) {
                    (Some(text), Some(when)) => Some(PendingBody::Ready(BodyDraft::Event {
                        text: text.clone(),
                        participants: std::mem::take(&mut mentions),
                        when,
                    })),
                    (None, _) => ok(&mut problems, Err("an event needs `text`".to_owned())),
                    (_, None) => ok(
                        &mut problems,
                        Err("an event needs `when` (YYYY-MM-DD, YYYY-MM, YYYY or a/b)".to_owned()),
                    ),
                }
            }
            FactKind::Attribute => {
                let subject = match &f.subject {
                    Some(_) => subject_ref,
                    None => ok(
                        &mut problems,
                        Err("an attribute needs `subject`".to_owned()),
                    ),
                };
                let value = f
                    .value
                    .as_deref()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .map(str::to_owned);
                if value.is_none() {
                    problems.push("an attribute needs `value`".to_owned());
                }
                let predicate = match f.predicate.as_deref().map(str::trim) {
                    Some(p) if !p.is_empty() => {
                        ok(&mut problems, self.resolve_predicate(p, f, index, plan))
                    }
                    _ => ok(
                        &mut problems,
                        Err("an attribute needs `predicate`".to_owned()),
                    ),
                };
                match (subject, predicate, value) {
                    (Some(subject), Some(pred), Some(value)) => Some(PendingBody::Triple {
                        subject,
                        pred,
                        value,
                        text: text.clone(),
                        when,
                    }),
                    _ => None,
                }
            }
        };
        match (body, problems.is_empty()) {
            (Some(body), true) => Ok(Pending { body, mentions }),
            _ => Err(problems),
        }
    }

    /// Plans the predicate for an attribute: an existing one, or a new one
    /// (defined or declared a synonym) to create in phase 2. Explains what
    /// to do if none can be had. Writes nothing.
    fn resolve_predicate(
        &self,
        name: &str,
        f: &FactArgs,
        index: usize,
        plan: &mut Plan,
    ) -> Result<PredRef, String> {
        let parsed = Name::new(name).map_err(|_| {
            format!(
                "predicate {name:?} is not snake_case: use lowercase letters, digits and `_`, \
                 for example `trip_destination`"
            )
        })?;
        if let Some(existing) = self.find_predicate(name) {
            return Ok(PredRef::Existing(existing.id));
        }
        // The same new predicate in two facts is defined once.
        if let Some(i) = plan.news.iter().position(|n| n.name == name) {
            plan.news[i].facts.push(index);
            return Ok(PredRef::New(i));
        }
        let description = f
            .predicate_description
            .as_deref()
            .map(str::trim)
            .unwrap_or_default()
            .to_owned();

        let how = if let Some(target) = f
            .synonym_of
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let Some(into) = self.find_predicate(target) else {
                return Err(format!(
                    "synonym_of {target:?} is not an existing predicate; call `vocabulary` for the list"
                ));
            };
            NewHow::Alias { into: into.id }
        } else {
            if description.is_empty() {
                return Err(format!(
                    "predicate {name:?} is new: give `predicate_description` (one line: what it means \
                     and what its value is), and `single: true` if a new value always replaces the old one. \
                     If an existing predicate fits, use it: call `vocabulary`"
                ));
            }
            NewHow::Define {
                single: f.single.unwrap_or(false),
                force: f.force_new_predicate.unwrap_or(false),
            }
        };
        plan.news.push(NewPredicate {
            name: name.to_owned(),
            parsed,
            description,
            how,
            facts: vec![index],
        });
        Ok(PredRef::New(plan.news.len() - 1))
    }

    /// Defines or aliases a planned predicate in the user space.
    fn define_new(&self, new: &NewPredicate) -> Result<PredicateId, String> {
        let name = &new.name;
        match new.how {
            NewHow::Alias { into } => self
                .mem
                .alias_predicate(self.user, new.parsed.clone(), new.description.clone(), into)
                .map_err(|e| {
                    format!(
                        "cannot make {name:?} a synonym: {}",
                        self.predicate_message(name, &e)
                    )
                }),
            NewHow::Define { single, force } => {
                let draft = PredicateDraft {
                    name: new.parsed.clone(),
                    description: new.description.clone(),
                    object: ValueType::Text,
                    cardinality: if single {
                        Cardinality::Single
                    } else {
                        Cardinality::Many
                    },
                };
                let defined = if force {
                    self.mem.define_predicate_unchecked(self.user, draft)
                } else {
                    self.mem.define_predicate(self.user, draft)
                };
                defined.map_err(|e| self.predicate_message(name, &e))
            }
        }
    }

    /// What a failed predicate definition means for the agent.
    fn predicate_message(&self, name: &str, e: &StoreError) -> String {
        match e {
            StoreError::PredicateSimilar { existing, .. } => {
                let (similar, description) = self
                    .mem
                    .predicate(*existing)
                    .map(|p| (p.name.to_string(), p.description))
                    .unwrap_or_else(|| (existing.to_string(), String::new()));
                format!(
                    "predicate {name:?} looks like `{similar}` ({description}); reuse `{similar}`, \
                     or set synonym_of: \"{similar}\", or force_new_predicate: true"
                )
            }
            StoreError::PredicateNotUniversal { word, reason, .. } => format!(
                "predicate {name:?} is not universal: {word:?} {reason}. Name the relation, not the thing \
                 (`trip_destination` with value \"Japan\", not `plans_trip_to_japan`)"
            ),
            StoreError::PredicateNameTooLong { max_words, .. } => format!(
                "predicate {name:?} has more than {max_words} words; shorten it to a general relation"
            ),
            StoreError::PredicateConflict { .. } => format!(
                "predicate {name:?} already exists with another type or cardinality; \
                 use it as it is (see `vocabulary`) or pick another name"
            ),
            other => format!("predicate {name:?}: {}", self.store_message(other)),
        }
    }

    /// Explains a store error to the agent.
    fn store_message(&self, e: &StoreError) -> String {
        match e {
            StoreError::DuplicatePair { subject, predicate } => format!(
                "the call sets two values of the single-valued predicate `{}` for {:?}; send only the last one",
                self.mem
                    .predicate(*predicate)
                    .map_or_else(|| predicate.to_string(), |p| p.name.to_string()),
                self.entity_key(*subject)
            ),
            StoreError::Conflict { .. } => {
                "the fact was changed by someone else meanwhile; recall it again and decide again"
                    .to_owned()
            }
            StoreError::NotCurrent(_) => {
                "the fact is already closed; `recall` or `about` shows its current version"
                    .to_owned()
            }
            StoreError::ShapeMismatch(_) => "a replacement must keep the kind of the fact, and \
                 for an attribute its subject and predicate. To change those, close this fact \
                 with `update` (no `text`, `value` or `when`) and `remember` a new one"
                .to_owned(),
            StoreError::ChangeBeforeValid { at, valid_from } => format!(
                "`since` {} is before the fact became true ({}); use a later date or leave `since` out",
                self.calendar.ymd(*at),
                self.calendar.ymd(*valid_from)
            ),
            StoreError::EmptyText => "a text field is empty".to_owned(),
            // Quoted: a provider may echo the text it was given.
            StoreError::Embed(e) => format!("the embedder failed: {:?}; try again", e.0),
            StoreError::SpaceArchived(_) => "the space is archived and read-only".to_owned(),
            StoreError::UnknownFact(id) => format!("no fact {id}"),
            StoreError::UnknownEpisode(id) => format!("no episode {id}"),
            StoreError::AlreadyRedacted(id) => format!(
                "{id} is already redacted; its content is gone from memory. \
                 Run `tessar purge` to erase it from the journal file on disk"
            ),
            StoreError::EpisodeAlreadyRedacted(id) => {
                format!("episode {id} is already redacted")
            }
            other => other.to_string(),
        }
    }

    // ---- entities --------------------------------------------------

    /// The space an entity lives in: `user` (person) always in the user
    /// space, else the one named, else the fact's.
    fn entity_space(e: &Entity, default: Space) -> Space {
        if is_user(e) {
            Space::User
        } else {
            e.space.unwrap_or(default)
        }
    }

    /// The entity to write: `user` in the user space; else in the space
    /// named; else where it already exists (project first, then user);
    /// else a new one in the fact's space.
    fn resolve(&self, e: &Entity, default: Space) -> Result<EntityRef, String> {
        let key =
            Key::new(&e.key).map_err(|_| format!("entity key {:?} is empty or too long", e.key))?;
        let space = if is_user(e) || e.space.is_some() {
            Self::entity_space(e, default)
        } else {
            [Space::Project, Space::User]
                .into_iter()
                .find(|&s| self.exists(s, e))
                .unwrap_or(default)
        };
        let kind = self.kind_id(space, &e.kind)?;
        Ok(EntityRef::Key { kind, key })
    }

    /// The entity facts of `space` are about by default: `user` in the user
    /// space, the project in the project space.
    fn own_entity(&self, space: Space) -> EntityRef {
        match space {
            Space::User => EntityRef::Key {
                kind: self.user_kinds["person"],
                key: Key::new("user").expect("`user` is a valid key"),
            },
            Space::Project => EntityRef::Key {
                kind: self.project_kinds["project"],
                key: self.project_key.clone(),
            },
        }
    }

    /// Whether the entity already exists in `space`.
    fn exists(&self, space: Space, e: &Entity) -> bool {
        self.kinds(space).get(e.kind.trim()).is_some_and(|&kind| {
            self.mem
                .find_entity(self.space_id(space), kind, &e.key)
                .is_some()
        })
    }

    fn kind_id(&self, space: Space, kind: &str) -> Result<EntityKindId, String> {
        self.kinds(space).get(kind.trim()).copied().ok_or_else(|| {
            format!(
                "unknown entity kind {:?}; use one of: {}",
                kind,
                KINDS.join(", ")
            )
        })
    }

    fn entity_key(&self, id: EntityId) -> String {
        self.mem
            .entity(id)
            .map_or_else(|| id.to_string(), |e| e.key.as_str().to_owned())
    }

    // ---- rendering -------------------------------------------------

    /// The note for [`Outcome::Resolved`]: what the write closed.
    fn resolved_note(&self, closed: FactId, others: u32) -> String {
        let was = self.mem.fact(closed).map_or_else(String::new, |c| {
            format!(
                " (was: {}, recorded {})",
                self.value_of(&c.body),
                self.calendar.ymd(c.recorded_at)
            )
        });
        let more = if others == 0 {
            String::new()
        } else {
            format!(" and {others} more")
        };
        format!(
            " (no new version; the contradicting current value {closed}{was}{more} was closed and is no longer current)"
        )
    }

    /// A value as text.
    fn value_of(&self, body: &FactBody) -> String {
        match body {
            FactBody::Triple { object, .. } => self.value_text(object),
            FactBody::Statement { text, .. } | FactBody::Event { text, .. } => text.clone(),
            FactBody::Redacted => REDACTED.to_owned(),
        }
    }

    fn value_text(&self, v: &Value) -> String {
        match v {
            Value::Text(t) => t.clone(),
            Value::Entity(id) => self.entity_key(*id),
            Value::Int(n) => n.to_string(),
            Value::Float(x) => x.get().to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Time(t) => self.calendar.ymd(*t),
            Value::Span(s) => self.calendar.span_text(*s),
        }
    }

    /// The sentence of a fact: its text, or `subject predicate: value`.
    fn sentence(&self, fact: &Fact) -> String {
        match &fact.body {
            FactBody::Statement { text, .. } | FactBody::Event { text, .. } => text.clone(),
            FactBody::Redacted => REDACTED.to_owned(),
            FactBody::Triple {
                subject,
                predicate,
                object,
                text,
                ..
            } => match text.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
                Some(t) => t.to_owned(),
                None => {
                    let name = self.mem.predicate(*predicate).map_or_else(
                        || predicate.to_string(),
                        |p| p.name.as_str().replace('_', " "),
                    );
                    format!(
                        "{} {name}: {}",
                        self.entity_key(*subject),
                        self.value_text(object)
                    )
                }
            },
        }
    }

    /// `fNN [recorded] [space] sentence [current; earlier: v (date)] (tense)`.
    /// `fNN` is the handle `update` takes.
    fn line(&self, fact: &Fact, now: Timestamp, with_earlier: bool, as_of: Option<&str>) -> String {
        format!(
            "{} [{}] [{}] {}",
            fact.id,
            self.calendar.ymd(fact.recorded_at),
            self.space_name(fact.space),
            self.detail(fact, now, with_earlier, as_of)
        )
    }

    /// A line without the handle, date and space: the sentence and its
    /// `[current; earlier: …]` and tense annotations.
    fn detail(
        &self,
        fact: &Fact,
        now: Timestamp,
        with_earlier: bool,
        as_of: Option<&str>,
    ) -> String {
        let mut line = self.sentence(fact);
        if with_earlier && matches!(fact.body, FactBody::Triple { .. }) {
            let earlier: Vec<String> = self
                .mem
                .history(fact.lineage)
                .iter()
                .filter(|h| h.version < fact.version && !h.is_redacted())
                .rev()
                .map(|h| {
                    format!(
                        "{} ({})",
                        self.value_of(&h.body),
                        self.calendar.ymd(h.recorded_at)
                    )
                })
                .collect();
            let state = if fact.is_current() {
                "current".to_owned()
            } else if let (Some(day), Some(now_fact)) = (as_of, self.mem.current(fact.lineage)) {
                format!("true on {day}; now: {}", self.value_of(&now_fact.body))
            } else {
                "no longer current".to_owned()
            };
            if !earlier.is_empty() || !fact.is_current() {
                if earlier.is_empty() {
                    let _ = write!(line, " [{state}]");
                } else {
                    let _ = write!(line, " [{state}; earlier: {}]", earlier.join(", "));
                }
            }
        }
        if let Some(span) = fact.body.when()
            && let Some(tense) = self.calendar.tense(span, now)
        {
            let _ = write!(
                line,
                " ({}: {})",
                Tense::word(tense),
                self.calendar.span_text(span)
            );
        }
        line
    }

    /// One hit as JSON: `id`, `space`, `recorded`, `text` (the line without
    /// handle, date and space), `kind`, `similarity`, `channels`, `current`.
    fn hit_json(&self, fact: &Fact, text: String, why: Option<&Why>) -> serde_json::Value {
        let kind = match fact.body {
            FactBody::Statement { .. } => "statement",
            FactBody::Triple { .. } => "attribute",
            FactBody::Event { .. } => "event",
            FactBody::Redacted => "redacted",
        };
        let mut channels = Vec::new();
        let mut similarity = None;
        if let Some(why) = why {
            if why.entity_rank.is_some() {
                channels.push("entity");
            }
            if why.keyword_rank.is_some() {
                channels.push("words");
            }
            if why.meaning_rank.is_some() {
                channels.push("meaning");
                similarity = why.similarity;
            }
        }
        serde_json::json!({
            "id": fact.id.to_string(),
            "space": self.space_name(fact.space),
            "recorded": self.calendar.ymd(fact.recorded_at),
            "text": text,
            "kind": kind,
            "similarity": similarity.map(|s| (f64::from(s) * 1000.0).round() / 1000.0),
            "channels": channels,
            "current": fact.is_current(),
        })
    }

    fn why(&self, why: &Why) -> String {
        let mut parts = Vec::new();
        if let Some(rank) = why.entity_rank {
            let names: Vec<String> = why.entities.iter().map(|&e| self.entity_key(e)).collect();
            parts.push(format!("entity #{rank} ({})", names.join(", ")));
        }
        if let Some(rank) = why.keyword_rank {
            parts.push(format!("words #{rank} ({})", why.words.join(" ")));
        }
        if let Some(rank) = why.meaning_rank {
            match why.similarity {
                Some(s) => parts.push(format!("meaning #{rank} (similarity {s:.2})")),
                None => parts.push(format!("meaning #{rank}")),
            }
        }
        if parts.is_empty() {
            "other".to_owned()
        } else {
            parts.join("; ")
        }
    }

    // ---- update ----------------------------------------------------

    /// The `update` tool.
    pub fn update(&self, args: UpdateArgs) -> Result<String, String> {
        self.update_rendered(args).map(|r| r.text)
    }

    /// The `update` tool with the outcome as JSON too.
    pub fn update_rendered(&self, args: UpdateArgs) -> Result<Rendered, String> {
        let handle = args.fact.trim();
        let id = parse_handle(handle)
            .ok_or_else(|| format!("`fact` {handle:?} is not a handle: use the leading `fNN` of a line from `recall` or `about`, for example \"f12\""))?;
        let fact = self.mem.fact(id).ok_or_else(|| format!("no fact {id}"))?;
        let clean = |s: &Option<String>| {
            s.as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        if args.reason == UpdateReason::Redact {
            return self.redact(&fact, &args).map(|(text, written)| Rendered {
                text,
                structured: written.to_value(),
            });
        }
        if fact.is_redacted() {
            return Err(format!(
                "{id} is redacted: its content was destroyed and it cannot be updated"
            ));
        }
        if fact.end.is_some() {
            return Err(match self.mem.current(fact.lineage) {
                Some(current) => format!(
                    "{id} is already closed; the current version is {}. Update that one",
                    current.id
                ),
                None => format!(
                    "{id} is already closed and has no current version; nothing to update. \
                     `remember` the fact again if it holds"
                ),
            });
        }

        let (text, value, when_arg) = (clean(&args.text), clean(&args.value), clean(&args.when));
        let since = clean(&args.since);
        let reason = match (args.reason, since) {
            (UpdateReason::Changed, None) => Reason::Change { at: None },
            (UpdateReason::Changed, Some(day)) => {
                let end = self
                    .calendar
                    .parse_as_of(&day)
                    .map_err(|e| format!("`since`: {e}"))?;
                Reason::Change {
                    at: Some(self.calendar.day_start(end)),
                }
            }
            (UpdateReason::Wrong, None) => Reason::Correction,
            (UpdateReason::Redact, _) => unreachable!("redact returns before this"),
            (UpdateReason::Wrong, Some(_)) => {
                return Err(
                    "`since` goes with reason \"changed\"; a \"wrong\" fact was never true, \
                     so it has no end date"
                        .to_owned(),
                );
            }
        };
        let when_new = when_arg
            .as_deref()
            .map(|w| {
                self.calendar
                    .parse_when(w)
                    .map_err(|e| format!("`when`: {e}"))
            })
            .transpose()?;

        let replacement = if text.is_none() && value.is_none() && when_new.is_none() {
            None
        } else {
            Some(Replacement {
                body: self.replacement_body(&fact, text, value, when_new)?,
                mentions: self.replacement_mentions(&fact),
            })
        };
        let had_replacement = replacement.is_some();
        let recorded = self
            .mem
            .update(Update {
                lineage: fact.lineage,
                expected_version: fact.version,
                reason,
                replacement,
                origin: Origin::Asserted { by: agent_key() },
            })
            .map_err(|e| format!("Nothing was changed. {}", self.store_message(&e)))?;

        let now = self.clock.now();
        let new_line = |id: FactId| {
            self.mem
                .fact(id)
                .map_or_else(|| id.to_string(), |f| self.line(&f, now, true, None))
        };
        let wrong = args.reason == UpdateReason::Wrong;
        let handle_of = FactId::to_string;
        let mut done = WrittenFact::new(Some(id.to_string()), outcome_word(recorded.outcome));
        let text = match recorded.outcome {
            Outcome::Superseded { previous } if wrong => {
                done.outcome = WriteOutcome::Corrected;
                done.id = Some(handle_of(&recorded.fact));
                done.previous = Some(handle_of(&previous));
                format!(
                    "{}: {previous} was never true. Replaced by: {}",
                    done.outcome.word(),
                    new_line(recorded.fact)
                )
            }
            Outcome::Superseded { previous } => {
                done.id = Some(handle_of(&recorded.fact));
                done.previous = Some(handle_of(&previous));
                let until = self
                    .valid_to(previous)
                    .map_or_else(String::new, |d| format!(" ({previous} was true until {d})"));
                format!(
                    "{}: {}{until}",
                    done.outcome.word(),
                    new_line(recorded.fact)
                )
            }
            Outcome::Closed if wrong => {
                done.outcome = WriteOutcome::Corrected;
                format!("{}: {id} (was never true)", done.outcome.word())
            }
            Outcome::Closed => format!(
                "{}: {id} (true until {})",
                done.outcome.word(),
                self.valid_to(id).unwrap_or_else(|| self.calendar.ymd(now))
            ),
            Outcome::Unchanged => {
                let hint = if matches!(fact.body, FactBody::Triple { .. }) && had_replacement {
                    " An attribute changes with a new `value` (or `when`); a new `text` alone is not a new version."
                } else {
                    ""
                };
                format!(
                    "{}: {id} already says that; nothing was written.{hint}",
                    done.outcome.word()
                )
            }
            // Only a `remember` keeps a value and closes the others; said
            // in full all the same, should an update ever do it.
            Outcome::Resolved { closed, others } => {
                done.closed = Some(handle_of(&closed));
                done.closed_others = (others > 0).then_some(others);
                format!(
                    "{}: {id} already says that and stays current.{}",
                    done.outcome.word(),
                    self.resolved_note(closed, others)
                )
            }
            // An update replaces or closes the head regardless of origin,
            // so a conflict cannot happen here; report it like a new fact.
            Outcome::Created | Outcome::Conflicting { .. } => {
                done.outcome = WriteOutcome::Created;
                done.id = Some(handle_of(&recorded.fact));
                format!("{}: {}", done.outcome.word(), new_line(recorded.fact))
            }
        };
        let written = Written {
            space: self.space_name(fact.space),
            facts: vec![done],
        };
        Ok(Rendered {
            text,
            structured: written.to_value(),
        })
    }

    /// `update` with reason "redact": destroys the content of `fact`, a
    /// current or an earlier version alike.
    fn redact(&self, fact: &Fact, args: &UpdateArgs) -> Result<(String, Written), String> {
        let given = [
            ("text", &args.text),
            ("value", &args.value),
            ("when", &args.when),
            ("since", &args.since),
        ]
        .into_iter()
        .filter(|(_, v)| v.as_deref().is_some_and(|s| !s.trim().is_empty()))
        .map(|(name, _)| format!("`{name}`"))
        .collect::<Vec<_>>();
        if !given.is_empty() {
            return Err(format!(
                "reason \"redact\" destroys the fact and takes only `fact`; remove {}. \
                 To replace the content instead, use reason \"wrong\" with `text`",
                given.join(", ")
            ));
        }
        let id = fact.id;
        self.mem
            .redact(id)
            .map_err(|e| format!("Nothing was changed. {}", self.store_message(&e)))?;
        let mut out = format!(
            "{}: {id} (content removed from memory; run `tessar purge` to erase it from the \
             journal file on disk)",
            WriteOutcome::Redacted.word()
        );
        if let Some(episode) = fact.episode {
            let _ = write!(
                out,
                ". The source text it was taken from ({episode}) is not removed by this call"
            );
        }
        let written = Written {
            space: self.space_name(fact.space),
            facts: vec![WrittenFact::new(
                Some(id.to_string()),
                WriteOutcome::Redacted,
            )],
        };
        Ok((out, written))
    }

    /// The mentions of a replacement: the old ones, plus the entity the
    /// space is about (the person or the project) unless the fact already
    /// names it. Facts of other repositories keep their mentions as they are.
    fn replacement_mentions(&self, fact: &Fact) -> Vec<EntityRef> {
        let mut mentions: Vec<EntityRef> =
            fact.mentions.iter().map(|&e| EntityRef::Id(e)).collect();
        let space = if fact.space == self.user {
            Space::User
        } else if fact.space == self.project {
            Space::Project
        } else {
            return mentions;
        };
        let (kind, key) = match space {
            Space::User => (self.user_kinds["person"], "user"),
            Space::Project => (self.project_kinds["project"], self.project_key.as_str()),
        };
        if let Some(own) = self.mem.find_entity(fact.space, kind, key)
            && !fact.entities().contains(&own.id)
        {
            mentions.push(EntityRef::Id(own.id));
        }
        mentions
    }

    /// The day a version stopped being true, if it was closed as changed.
    fn valid_to(&self, id: FactId) -> Option<String> {
        match self.mem.fact(id)?.end?.ending {
            Ending::Changed { valid_to } => Some(self.calendar.ymd(valid_to)),
            Ending::Corrected => None,
        }
    }

    /// The body of an update's replacement: the old one with the given
    /// fields swapped.
    fn replacement_body(
        &self,
        fact: &Fact,
        text: Option<String>,
        value: Option<String>,
        when_new: Option<TimeSpan>,
    ) -> Result<BodyDraft, String> {
        let handle = fact.id;
        if value.is_some() && !matches!(fact.body, FactBody::Triple { .. }) {
            return Err(format!(
                "`value` is for attributes, and {handle} is not one; put the new sentence in `text`"
            ));
        }
        Ok(match &fact.body {
            FactBody::Redacted => {
                return Err(format!("{handle} is redacted; there is nothing to update"));
            }
            FactBody::Statement { text: old, when } => BodyDraft::Statement {
                text: text.unwrap_or_else(|| old.clone()),
                when: when_new.or(*when),
            },
            FactBody::Event {
                text: old,
                participants,
                when,
            } => BodyDraft::Event {
                text: text.unwrap_or_else(|| old.clone()),
                participants: participants.iter().map(|&e| EntityRef::Id(e)).collect(),
                when: when_new.unwrap_or(*when),
            },
            FactBody::Triple {
                subject,
                predicate,
                object,
                text: old,
                when,
            } => BodyDraft::Triple {
                subject: EntityRef::Id(*subject),
                predicate: *predicate,
                object: ObjectDraft::Value(value.map_or_else(|| object.clone(), Value::Text)),
                text: text.or_else(|| old.clone()),
                when: when_new.or(*when),
            },
        })
    }

    // ---- recall and about ------------------------------------------

    /// The `recall` tool.
    pub fn recall(&self, args: RecallArgs) -> Result<String, String> {
        self.recall_rendered(args).map(|r| r.text)
    }

    /// The `recall` tool with its hits as JSON too.
    pub fn recall_rendered(&self, args: RecallArgs) -> Result<Rendered, String> {
        let query = args.query.trim();
        if query.is_empty() {
            return Err("`query` is empty".to_owned());
        }
        let day = args
            .as_of
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let view = match day {
            Some(day) => View::TrueAt(
                self.calendar
                    .parse_as_of(day)
                    .map_err(|e| format!("`as_of`: {e}"))?,
            ),
            None => View::Current,
        };
        let spaces = match args.space.unwrap_or_default() {
            RecallSpace::Project => vec![self.project],
            RecallSpace::User => vec![self.user],
            RecallSpace::All => Vec::new(),
        };
        let limit = args.limit.unwrap_or(10).clamp(1, MAX_LIMIT);
        let recalled = self.mem.recall(&Recall {
            spaces,
            near: vec![self.project, self.user],
            view,
            limit,
            ..Recall::new(query)
        });
        let now = self.clock.now();
        let mut out = String::new();
        let mut hits = Vec::new();
        if recalled.hits.is_empty() {
            out.push_str("Nothing found.");
        }
        for (i, hit) in recalled.hits.iter().enumerate() {
            hits.push(self.hit_json(
                &hit.fact,
                self.detail(&hit.fact, now, true, day),
                Some(&hit.why),
            ));
            if i > 0 {
                out.push('\n');
            }
            let _ = write!(
                out,
                "{}. {} | found by: {}",
                i + 1,
                self.line(&hit.fact, now, true, day),
                self.why(&hit.why)
            );
        }
        if let Some(degraded) = &recalled.degraded {
            let _ = write!(
                out,
                "\nWarning: {degraded}. Results come from the other channels only."
            );
        }
        Ok(Rendered {
            text: out,
            structured: serde_json::json!({ "hits": hits }),
        })
    }

    /// [`Self::detail`] for `expand`, which also reads closed versions: a
    /// statement or event that is no longer current says so and names the
    /// version that is (an attribute already says it in its annotation).
    fn expanded_detail(&self, fact: &Fact, now: Timestamp) -> String {
        let mut detail = self.detail(fact, now, true, None);
        if !fact.is_current() && !matches!(fact.body, FactBody::Triple { .. }) {
            match self.mem.current(fact.lineage) {
                Some(now_fact) => {
                    let _ = write!(detail, " [no longer current; now {}]", now_fact.id);
                }
                None => detail.push_str(" [no longer current]"),
            }
        }
        detail
    }

    /// The `expand` tool.
    pub fn expand(&self, args: ExpandArgs) -> Result<String, String> {
        self.expand_rendered(args).map(|r| r.text)
    }

    /// The `expand` tool with the facts it found as JSON too, in the order
    /// asked. A handle that names nothing, or a redacted fact, gets a line of
    /// its own and no entry in the JSON; only a list of the wrong size fails.
    pub fn expand_rendered(&self, args: ExpandArgs) -> Result<Rendered, String> {
        let n = args.handles.len();
        if n == 0 {
            return Err(format!(
                "`handles` is empty: give 1 to {MAX_EXPAND} handles like \"f12\""
            ));
        }
        if n > MAX_EXPAND {
            return Err(format!(
                "`handles` has {n} entries: give at most {MAX_EXPAND}"
            ));
        }
        let now = self.clock.now();
        let mut seen = HashSet::new();
        let mut lines = Vec::new();
        let mut hits = Vec::new();
        for raw in &args.handles {
            let raw = raw.trim();
            let Some(id) = parse_handle(raw) else {
                lines.push(format!(
                    "- {raw:?}: not a handle, use the leading `fNN` of a line from `recall` or `about`"
                ));
                continue;
            };
            if !seen.insert(id) {
                continue;
            }
            match self.mem.fact(id) {
                None => lines.push(format!("- {id}: not found")),
                Some(fact) if fact.is_redacted() => lines.push(format!("- {id}: redacted")),
                Some(fact) => {
                    let detail = self.expanded_detail(&fact, now);
                    lines.push(format!(
                        "- {} [{}] [{}] {detail}",
                        fact.id,
                        self.calendar.ymd(fact.recorded_at),
                        self.space_name(fact.space)
                    ));
                    hits.push(self.hit_json(&fact, detail, None));
                }
            }
        }
        Ok(Rendered {
            text: lines.join("\n"),
            structured: serde_json::json!({ "hits": hits }),
        })
    }

    /// Every version of every fact about an entity, closed and corrected
    /// ones included. The store has no such read, so this walks the dense
    /// fact ids.
    fn all_facts_about(&self, entity: EntityId) -> Vec<Fact> {
        let facts = (0..)
            .map_while(|n| parse_handle(&format!("f{n}")).and_then(|id| self.mem.fact(id)))
            .collect::<Vec<_>>();
        // A redacted version has lost its mentions; it belongs to the entity
        // through the chain it sits in.
        let lineages: HashSet<_> = facts
            .iter()
            .filter(|f| f.entities().contains(&entity))
            .map(|f| f.lineage)
            .collect();
        facts
            .into_iter()
            .filter(|f| {
                f.entities().contains(&entity) || (f.is_redacted() && lineages.contains(&f.lineage))
            })
            .collect()
    }

    /// The `about` tool.
    pub fn about(&self, args: AboutArgs) -> Result<String, String> {
        self.about_rendered(args).map(|r| r.text)
    }

    /// The `about` tool with its facts as JSON too, oldest first.
    pub fn about_rendered(&self, args: AboutArgs) -> Result<Rendered, String> {
        let e = &args.entity;
        let spaces: Vec<Space> = if is_user(e) {
            vec![Space::User]
        } else if let Some(space) = e.space {
            vec![space]
        } else {
            vec![Space::Project, Space::User]
        };
        let mut found = None;
        for space in spaces {
            let kind = self.kind_id(space, &e.kind)?;
            if let Some(entity) = self.mem.find_entity(self.space_id(space), kind, &e.key) {
                found = Some(entity);
                break;
            }
        }
        let Some(entity) = found else {
            return Ok(Rendered {
                text: format!("No {} named {:?} is known.", e.kind.trim(), e.key.trim()),
                structured: serde_json::json!({ "hits": [] }),
            });
        };
        let now = self.clock.now();
        let history = args.history.unwrap_or(false);
        let mut facts = if history {
            self.all_facts_about(entity.id)
        } else {
            self.mem.facts_about(entity.id, View::Current)
        };
        facts.sort_by_key(|f| (f.recorded_at, f.id));

        let mut out = format!(
            "{} ({} in space `{}`): {} fact(s)",
            entity.key,
            e.kind.trim(),
            self.space_name(entity.space),
            facts.len()
        );
        let mut hits = Vec::new();
        for f in &facts {
            let mut detail = self.detail(f, now, !history, None);
            if f.is_redacted() {
                detail = format!("[redacted, version {}]", f.version);
            } else if history {
                let _ = match f.end.map(|end| end.ending) {
                    None => write!(detail, " [version {}, current]", f.version),
                    Some(tessar_core::model::Ending::Changed { valid_to }) => {
                        write!(
                            detail,
                            " [version {}, until {}]",
                            f.version,
                            self.calendar.ymd(valid_to)
                        )
                    }
                    Some(tessar_core::model::Ending::Corrected) => {
                        write!(detail, " [version {}, corrected]", f.version)
                    }
                };
            }
            let _ = write!(
                out,
                "\n- {} [{}] [{}] {detail}",
                f.id,
                self.calendar.ymd(f.recorded_at),
                self.space_name(f.space)
            );
            hits.push(self.hit_json(f, detail, None));
        }
        Ok(Rendered {
            text: out,
            structured: serde_json::json!({ "hits": hits }),
        })
    }
}

/// Predicates a `remember` call will have to create, found in phase 1.
#[derive(Default)]
struct Plan {
    news: Vec<NewPredicate>,
}

struct NewPredicate {
    name: String,
    parsed: Name,
    description: String,
    how: NewHow,
    /// The facts (0-based) that use it.
    facts: Vec<usize>,
}

enum NewHow {
    Define { single: bool, force: bool },
    Alias { into: PredicateId },
}

/// A predicate in a prepared fact: existing, or the n-th of the plan.
#[derive(Clone, Copy)]
enum PredRef {
    Existing(PredicateId),
    New(usize),
}

enum PendingBody {
    Ready(BodyDraft),
    Triple {
        subject: EntityRef,
        pred: PredRef,
        value: String,
        text: Option<String>,
        when: Option<TimeSpan>,
    },
}

/// A checked fact that waits for its predicate to exist.
struct Pending {
    body: PendingBody,
    mentions: Vec<EntityRef>,
}

impl Pending {
    /// The draft, given the ids of the plan's new predicates.
    fn into_draft(self, ids: &[PredicateId]) -> FactDraft {
        let body = match self.body {
            PendingBody::Ready(body) => body,
            PendingBody::Triple {
                subject,
                pred,
                value,
                text,
                when,
            } => BodyDraft::Triple {
                subject,
                predicate: match pred {
                    PredRef::Existing(id) => id,
                    PredRef::New(i) => ids[i],
                },
                object: ObjectDraft::Value(Value::Text(value)),
                text,
                when,
            },
        };
        FactDraft {
            body,
            mentions: self.mentions,
            valid_from: None,
            expected_version: None,
        }
    }
}

/// The id in a handle like `f12`.
fn parse_handle(s: &str) -> Option<FactId> {
    use serde::Deserialize as _;
    use serde::de::value::{Error, U32Deserializer};
    let digits = s.strip_prefix(['f', 'F'])?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // Ids are plain numbers on the wire; the store checks the fact exists.
    FactId::deserialize(U32Deserializer::<Error>::new(digits.parse().ok()?)).ok()
}

/// Whether the entity is `user`, the person: it always lives in the user
/// space.
fn is_user(e: &Entity) -> bool {
    e.key.trim().eq_ignore_ascii_case("user") && e.kind.trim() == "person"
}

/// Keeps the value of `r`, or records its problem.
fn ok<T>(problems: &mut Vec<String>, r: Result<T, String>) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(p) => {
            problems.push(p);
            None
        }
    }
}

fn cardinality_word(c: Cardinality) -> &'static str {
    match c {
        Cardinality::Single => "single",
        Cardinality::Many => "many",
    }
}

fn agent_key() -> Key {
    Key::new(AGENT).expect("the agent name is a valid key")
}
