//! The mapping layer over an in-memory log and a fake embedder: no model,
//! no GPU.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde_json::json;
use tessar_core::clock::ManualClock;
use tessar_core::embed::{EmbedError, Embedder};
use tessar_core::log::MemLog;
use tessar_core::model::{Key, Origin, Timestamp};
use tessar_core::store::{BodyDraft, FactDraft, Memory, Remember, Semantic};
use tessar_mcp::api::Tessar;
use tessar_mcp::args::{AboutArgs, ExpandArgs, LessonArgs, RecallArgs, RememberArgs, UpdateArgs};
use tessar_mcp::when::{Calendar, DAY_MS, days_from_civil};

const DIMS: usize = 64;
const STOP: [&str; 9] = ["the", "a", "an", "of", "in", "to", "is", "where", "subject"];

/// Bag of words hashed into 64 buckets: the same words, the same vector.
struct Bag;

impl Bag {
    fn vector(text: &str) -> Vec<f32> {
        let mut v = vec![0.0f32; DIMS];
        v[DIMS - 1] = 0.05;
        for word in text
            .split(|c: char| !c.is_alphanumeric())
            .map(str::to_lowercase)
            .filter(|w| !w.is_empty() && !STOP.contains(&w.as_str()))
        {
            let mut h = DefaultHasher::new();
            word.hash(&mut h);
            v[(h.finish() % (DIMS as u64 - 1)) as usize] += 1.0;
        }
        v
    }
}

impl Embedder for Bag {
    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(texts.iter().map(|t| Self::vector(t)).collect())
    }

    fn embed_query(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        Ok(Self::vector(text))
    }
}

struct Fixture {
    api: Tessar,
    mem: Memory,
    clock: Arc<ManualClock>,
}

fn fixture() -> Fixture {
    let clock = Arc::new(ManualClock::new(Timestamp::from_millis(
        days_from_civil(2026, 11, 8) * DAY_MS + 12 * 3_600_000,
    )));
    let mem = Memory::open_with(
        MemLog::new(),
        clock.clone(),
        Semantic {
            embedder: Arc::new(Bag),
            dims: DIMS,
            near_bonus: 0.05,
            predicate_threshold: 0.70,
        },
    )
    .unwrap();
    let api = Tessar::bootstrap(mem.clone(), clock.clone(), "tessar", &|w| panic!("{w}"))
        .unwrap()
        .with_calendar(Calendar::utc());
    Fixture { api, mem, clock }
}

fn remember(f: &Fixture, v: serde_json::Value) -> Result<String, String> {
    f.api
        .remember(serde_json::from_value::<RememberArgs>(v).unwrap())
}

fn recall(f: &Fixture, v: serde_json::Value) -> Result<String, String> {
    f.api
        .recall(serde_json::from_value::<RecallArgs>(v).unwrap())
}

fn about(f: &Fixture, v: serde_json::Value) -> Result<String, String> {
    f.api.about(serde_json::from_value::<AboutArgs>(v).unwrap())
}

fn update(f: &Fixture, v: serde_json::Value) -> Result<String, String> {
    f.api
        .update(serde_json::from_value::<UpdateArgs>(v).unwrap())
}

/// The first fact handle (`f12`) in a tool's output.
fn handle(out: &str) -> String {
    out.split(|c: char| !c.is_alphanumeric())
        .find(|w| w.len() > 1 && w.starts_with('f') && w[1..].bytes().all(|b| b.is_ascii_digit()))
        .unwrap_or_else(|| panic!("no handle in {out}"))
        .to_owned()
}

fn user() -> serde_json::Value {
    json!({"key": "user", "kind": "person"})
}

#[test]
fn bootstrap_is_idempotent() {
    let f = fixture();
    let before = f.api.vocabulary();
    let again = Tessar::bootstrap(f.mem.clone(), f.clock.clone(), "tessar", &|w| panic!("{w}"))
        .unwrap()
        .with_calendar(Calendar::utc());
    assert_eq!(again.vocabulary(), before);
    assert!(f.mem.space_named("user").is_some());
    assert!(f.mem.space_named("tessar").is_some());
}

#[test]
fn statement_round_trip() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"facts": [{"kind": "statement", "text": "The journal uses JSON lines with a checksum"}],
               "source": "chat about the journal"}),
    )
    .unwrap();
    assert!(out.contains("created"), "{out}");
    let found = recall(&f, json!({"query": "checksum"})).unwrap();
    assert!(found.contains("JSON lines with a checksum"), "{found}");
    assert!(found.contains("[tessar]"), "{found}");
    assert!(found.contains("found by:"), "{found}");
}

#[test]
fn attribute_round_trip_finds_text_by_word() {
    let f = fixture();
    remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "lives_in",
            "value": "Lisbon", "text": "User lives in Lisbon"}]}),
    )
    .unwrap();
    let found = recall(&f, json!({"query": "Lisbon", "space": "user"})).unwrap();
    assert!(found.contains("User lives in Lisbon"), "{found}");
    assert!(found.contains("[user]"), "{found}");
    // Without text the triple renders as "subject predicate: value".
    remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "occupation", "value": "pilot"}]}),
    )
    .unwrap();
    let found = recall(&f, json!({"query": "pilot"})).unwrap();
    assert!(found.contains("user occupation: pilot"), "{found}");
}

#[test]
fn single_valued_write_reports_superseded() {
    let f = fixture();
    let write = |city: &str| {
        remember(
            &f,
            json!({"space": "user", "facts": [{
                "kind": "attribute", "subject": user(), "predicate": "lives_in", "value": city,
                "text": format!("User lives in {city}")}]}),
        )
        .unwrap()
    };
    assert!(write("Boston").contains("created"));
    f.clock.advance(DAY_MS);
    let out = write("Denver");
    assert!(
        out.contains("superseded (was: Boston, recorded 2026-11-08)"),
        "{out}"
    );
    assert!(write("Denver").contains("unchanged"));

    let found = recall(&f, json!({"query": "where does the user live"})).unwrap();
    assert!(
        found.contains("User lives in Denver [current; earlier: Boston (2026-11-08)]"),
        "{found}"
    );
    assert!(!found.contains("User lives in Boston ["), "{found}");

    let hist = about(&f, json!({"entity": user(), "history": true})).unwrap();
    assert!(
        hist.contains("User lives in Boston") && hist.contains("User lives in Denver"),
        "{hist}"
    );
    assert!(hist.contains("[version 1, until 2026-11-09]"), "{hist}");
}

/// An inferred value beside the asserted one (written past the MCP layer,
/// which only asserts): asserting the same value again keeps it and closes
/// the inferred one, and the result says so.
#[test]
fn repeating_a_value_that_has_a_contradicting_one_reports_kept() {
    use tessar_core::model::{Confidence, FactBody, Value};
    use tessar_core::store::{EntityRef, ObjectDraft};

    let f = fixture();
    let write = || {
        remember(
            &f,
            json!({"space": "user", "facts": [{
                "kind": "attribute", "subject": user(), "predicate": "lives_in",
                "value": "Boston", "text": "User lives in Boston"}]}),
        )
        .unwrap()
    };
    assert!(write().contains("created"));
    let space = f.mem.space_named("user").unwrap().id;
    let kind = f.mem.kind_named(space, "person").unwrap();
    let who = f.mem.find_entity(space, kind, "user").unwrap().id;
    let lives_in = f.mem.predicate_named(space, "lives_in").unwrap().id;
    let asserted = f.mem.values_of(who, lives_in);
    assert!(matches!(asserted[0].body, FactBody::Triple { .. }));
    let guess = f
        .mem
        .remember(Remember {
            space,
            origin: Origin::Inferred {
                by: Key::new("model").unwrap(),
                confidence: Confidence::new(0.5).unwrap(),
            },
            episode: None,
            facts: vec![FactDraft::new(BodyDraft::Triple {
                subject: EntityRef::Id(who),
                predicate: lives_in,
                object: ObjectDraft::Value(Value::Text("Denver".into())),
                text: None,
                when: None,
            })],
        })
        .unwrap()
        .facts[0]
        .fact;
    assert_eq!(f.mem.values_of(who, lives_in).len(), 2);

    f.clock.advance(DAY_MS);
    let out = write();
    let expected = format!("1. kept (already known): {} ", asserted[0].id);
    assert!(out.contains(&expected), "{out}");
    let note = format!(
        "(no new version; the contradicting current value {guess} (was: Denver, recorded 2026-11-08) was closed and is no longer current)"
    );
    assert!(out.contains(&note), "{out}");
    assert_eq!(f.mem.values_of(who, lives_in), asserted);
    assert!(write().contains("unchanged"));
}

#[test]
fn as_of_shows_the_older_value() {
    let f = fixture();
    let write = |city: &str| {
        remember(
            &f,
            json!({"space": "user", "facts": [{
                "kind": "attribute", "subject": user(), "predicate": "lives_in", "value": city,
                "text": format!("User lives in {city}")}]}),
        )
        .unwrap()
    };
    write("Boston");
    f.clock.advance(3 * DAY_MS);
    write("Denver");
    let then = recall(&f, json!({"query": "User lives", "as_of": "2026-11-09"})).unwrap();
    assert!(then.contains("User lives in Boston"), "{then}");
    assert!(
        then.contains("[true on 2026-11-09; now: Denver; earlier:")
            || then.contains("[true on 2026-11-09; now: Denver]"),
        "{then}"
    );
    assert!(!then.contains("User lives in Denver"), "{then}");
    assert!(recall(&f, json!({"query": "x", "as_of": "yesterday"})).is_err());
}

#[test]
fn user_resolves_in_user_space_from_a_project_write() {
    let f = fixture();
    remember(
        &f,
        json!({"facts": [{
            "kind": "attribute", "subject": user(), "predicate": "prefers",
            "value": "tabs", "text": "User prefers tabs in this repository"}]}),
    )
    .unwrap();
    let user_space = f.mem.space_named("user").unwrap().id;
    let project_space = f.mem.space_named("tessar").unwrap().id;
    let person_user = f.mem.kind_named(user_space, "person").unwrap();
    let person_project = f.mem.kind_named(project_space, "person").unwrap();
    assert!(f.mem.find_entity(user_space, person_user, "user").is_some());
    assert!(
        f.mem
            .find_entity(project_space, person_project, "user")
            .is_none()
    );
    let list = about(&f, json!({"entity": user()})).unwrap();
    assert!(
        list.contains("User prefers tabs in this repository"),
        "{list}"
    );
    assert!(list.contains("in space `user`"), "{list}");
}

#[test]
fn new_predicate_with_description_lands_in_the_user_space() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"facts": [{
            "kind": "attribute", "subject": {"key": "tessar", "kind": "project"},
            "predicate": "espresso_machine", "single": true,
            "predicate_description": "coffee brewing gadget model somebody operates",
            "value": "Rancilio", "text": "tessar espresso machine is a Rancilio"}]}),
    )
    .unwrap();
    assert!(out.contains("created"), "{out}");
    let user_space = f.mem.space_named("user").unwrap().id;
    let def = f
        .mem
        .predicate_named(user_space, "espresso_machine")
        .unwrap();
    assert_eq!(
        def.description,
        "coffee brewing gadget model somebody operates"
    );
    assert!(
        f.api
            .vocabulary()
            .contains("espresso_machine (single): coffee brewing")
    );
}

#[test]
fn new_predicate_without_description_is_refused() {
    let f = fixture();
    let err = remember(
        &f,
        json!({"facts": [{
            "kind": "attribute", "subject": user(), "predicate": "shoe_size", "value": "44"}]}),
    )
    .unwrap_err();
    assert!(err.contains("predicate_description"), "{err}");
    assert!(err.starts_with("Nothing was written"), "{err}");
}

#[test]
fn similar_predicate_is_a_tool_error_and_writes_no_facts() {
    let f = fixture();
    let err = remember(
        &f,
        json!({"facts": [
            {"kind": "statement", "text": "Should not be written"},
            {"kind": "attribute", "subject": user(), "predicate": "lives_place", "value": "Oslo",
             "predicate_description": "the place where the subject lives"}]}),
    )
    .unwrap_err();
    assert!(err.contains("fact 2"), "{err}");
    assert!(
        err.contains("predicate \"lives_place\" looks like `lives_in`"),
        "{err}"
    );
    assert!(
        err.contains("synonym_of: \"lives_in\"") && err.contains("force_new_predicate: true"),
        "{err}"
    );
    assert!(
        f.mem
            .recall(&tessar_core::store::Recall::new("written"))
            .hits
            .is_empty()
    );
    assert!(
        f.mem
            .predicate_named(f.mem.space_named("user").unwrap().id, "lives_place")
            .is_none()
    );
}

#[test]
fn synonym_of_declares_a_synonym() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "home_city", "value": "Oslo",
            "synonym_of": "lives_in", "predicate_description": "where the subject lives",
            "text": "User lives in Oslo"}]}),
    )
    .unwrap();
    assert!(out.contains("created"), "{out}");
    let vocab = f.api.vocabulary();
    assert!(
        vocab.contains("lives_in (single)") && vocab.contains("synonyms: home_city"),
        "{vocab}"
    );
    assert!(
        !vocab.lines().any(|l| l.starts_with("home_city")),
        "{vocab}"
    );
    // The synonym replaces the value written under the canonical name.
    f.clock.advance(1);
    let out = remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "lives_in", "value": "Rome",
            "text": "User lives in Rome"}]}),
    )
    .unwrap();
    assert!(out.contains("superseded (was: Oslo"), "{out}");
}

#[test]
fn force_new_predicate_defines_it_anyway() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "home_city", "value": "Oslo",
            "predicate_description": "the place where the subject lives",
            "force_new_predicate": true, "text": "User lives in Oslo"}]}),
    )
    .unwrap();
    assert!(out.contains("created"), "{out}");
    assert!(f.api.vocabulary().contains("home_city (many)"));
}

#[test]
fn non_universal_and_malformed_predicates_explain_themselves() {
    let f = fixture();
    let attr = |p: &str| {
        json!({"facts": [{"kind": "attribute", "subject": user(), "predicate": p, "value": "x",
                          "predicate_description": "something odd about the subject"}]})
    };
    let err = remember(&f, attr("plans_trip_to_2027")).unwrap_err();
    assert!(err.contains("not universal"), "{err}");
    let err = remember(&f, attr("Plans Trip")).unwrap_err();
    assert!(err.contains("snake_case"), "{err}");
    let err = remember(&f, attr("one_two_three_four_five")).unwrap_err();
    assert!(err.contains("more than"), "{err}");
}

#[test]
fn vocabulary_lists_the_starter_set() {
    let f = fixture();
    let vocab = f.api.vocabulary();
    let lines: Vec<&str> = vocab.lines().collect();
    assert_eq!(lines.len(), tessar_core::vocab::starter().len());
    assert_eq!(
        lines[0],
        "lives_in (single): the place where the subject lives"
    );
    assert!(lines.contains(&"owns (many): a thing the subject owns"));
    assert_eq!(f.api.vocabulary_summary(), vocab);
}

#[test]
fn about_lists_facts_across_spaces() {
    let f = fixture();
    remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "statement", "text": "Anna is the user's sister",
            "mentions": [{"key": "Anna", "kind": "person"}]}]}),
    )
    .unwrap();
    remember(
        &f,
        json!({"facts": [{
            "kind": "event", "text": "Anna reviews the tessar design", "when": "2026-11-20",
            "mentions": [{"key": "Anna", "kind": "person"}]}]}),
    )
    .unwrap();
    let list = about(
        &f,
        json!({"entity": {"key": "anna", "kind": "person", "space": "user"}}),
    )
    .unwrap();
    assert!(list.contains("Anna is the user's sister"), "{list}");
    assert!(list.contains("Anna reviews the tessar design"), "{list}");
    assert!(
        list.contains("[tessar]") && list.contains("[user]"),
        "{list}"
    );
    assert!(list.contains("(future: 2026-11-20)"), "{list}");
    assert!(
        about(&f, json!({"entity": {"key": "Nobody", "kind": "person"}}))
            .unwrap()
            .contains("No person named")
    );
    assert!(about(&f, json!({"entity": {"key": "x", "kind": "robot"}})).is_err());
}

#[test]
fn events_need_a_valid_when_and_get_a_tense_tag() {
    let f = fixture();
    let err = remember(&f, json!({"facts": [{"kind": "event", "text": "Launch"}]})).unwrap_err();
    assert!(err.contains("`when`"), "{err}");
    let err = remember(
        &f,
        json!({"facts": [{"kind": "event", "text": "Launch", "when": "2026-02-30"}]}),
    )
    .unwrap_err();
    assert!(err.contains("no such day"), "{err}");
    remember(
        &f,
        json!({"facts": [
            {"kind": "event", "text": "Beta launch happened", "when": "2026-10-01"},
            {"kind": "event", "text": "Beta review week", "when": "2026-11-05/2026-11-12"},
            {"kind": "event", "text": "Public launch is planned", "when": "2027-03"}]}),
    )
    .unwrap();
    let found = recall(&f, json!({"query": "launch review beta", "limit": 5})).unwrap();
    assert!(
        found.contains("Beta launch happened (past: 2026-10-01)"),
        "{found}"
    );
    assert!(
        found.contains("Beta review week (now: 2026-11-05 to 2026-11-12)"),
        "{found}"
    );
    assert!(
        found.contains("Public launch is planned (future: 2027-03-01 to 2027-03-31)"),
        "{found}"
    );
}

#[test]
fn duplicate_pair_in_one_call_is_reported_with_a_hint() {
    let f = fixture();
    let one = |v: &str| json!({"kind": "attribute", "subject": user(), "predicate": "lives_in", "value": v});
    let err = remember(&f, json!({"space": "user", "facts": [one("A"), one("B")]})).unwrap_err();
    assert!(
        err.contains("two values of the single-valued predicate `lives_in`"),
        "{err}"
    );
}

#[test]
fn bad_input_is_a_tool_error() {
    let f = fixture();
    assert!(remember(&f, json!({"facts": []})).is_err());
    assert!(remember(&f, json!({"facts": [{"kind": "statement"}]})).is_err());
    assert!(remember(
        &f,
        json!({"facts": [{"kind": "statement", "text": "x", "mentions": [{"key": "a", "kind": "alien"}]}]})
    )
    .unwrap_err()
    .contains("person, place"));
    assert!(recall(&f, json!({"query": "  "})).is_err());
    let none = recall(&f, json!({"query": "anything"})).unwrap();
    assert_eq!(none, "Nothing found.");
}

#[test]
fn tools_carry_descriptions_and_schemas() {
    use rmcp::ServerHandler;
    let server = tessar_mcp::server::TessarServer::new(fixture().api);
    for name in [
        "remember",
        "recall",
        "vocabulary",
        "about",
        "update",
        "lesson",
        "expand",
    ] {
        let tool = server
            .get_tool(name)
            .unwrap_or_else(|| panic!("no tool {name}"));
        assert!(
            tool.description.as_deref().is_some_and(|d| d.len() > 100),
            "{name}"
        );
        if std::env::var_os("TESSAR_PRINT_TOOLS").is_some() {
            println!(
                "=== {name}\n{}\n{}",
                tool.description.as_deref().unwrap(),
                serde_json::to_string_pretty(&*tool.input_schema).unwrap()
            );
        }
    }
    let remember = server.get_tool("remember").unwrap();
    let description = remember.description.unwrap();
    assert!(description.contains("lives_in (single): the place where the subject lives"));
    assert!(description.contains("`vocabulary` for the live list"));
    let schema =
        serde_json::to_string(&*server.get_tool("remember").unwrap().input_schema).unwrap();
    for field in [
        "synonym_of",
        "force_new_predicate",
        "predicate_description",
        "mentions",
        "source",
    ] {
        assert!(schema.contains(field), "{field}");
    }
    let info = server.get_info();
    assert_eq!(info.server_info.name, "tessar");
    assert!(info.capabilities.tools.is_some());
}

#[test]
fn a_failed_call_defines_no_predicates() {
    let f = fixture();
    let err = remember(
        &f,
        json!({"facts": [
            {"kind": "attribute", "subject": user(), "predicate": "espresso_machine",
             "predicate_description": "coffee brewing gadget model somebody operates", "value": "Rancilio"},
            {"kind": "statement"}]}),
    )
    .unwrap_err();
    assert!(
        err.starts_with("Nothing was written, no predicates either"),
        "{err}"
    );
    let user_space = f.mem.space_named("user").unwrap().id;
    assert!(
        f.mem
            .predicate_named(user_space, "espresso_machine")
            .is_none()
    );
}

#[test]
fn a_similar_predicate_after_a_good_one_reports_what_was_kept() {
    let f = fixture();
    let err = remember(
        &f,
        json!({"facts": [
            {"kind": "attribute", "subject": user(), "predicate": "espresso_machine",
             "predicate_description": "coffee brewing gadget model somebody operates", "value": "Rancilio"},
            {"kind": "attribute", "subject": user(), "predicate": "lives_place", "value": "Oslo",
             "predicate_description": "the place where the subject lives"}]}),
    )
    .unwrap_err();
    assert!(err.starts_with("No facts were written"), "{err}");
    assert!(
        err.contains("Predicates defined and kept: `espresso_machine`"),
        "{err}"
    );
    assert!(
        f.mem
            .recall(&tessar_core::store::Recall::new("Rancilio"))
            .hits
            .is_empty()
    );
}

#[test]
fn one_new_predicate_in_two_facts_is_defined_once() {
    let f = fixture();
    let fact = |v: &str| {
        json!({"kind": "attribute", "subject": user(), "predicate": "espresso_machine",
        "predicate_description": "coffee brewing gadget model somebody operates", "value": v})
    };
    let out = remember(&f, json!({"facts": [fact("Rancilio"), fact("Gaggia")]})).unwrap();
    assert!(out.matches("created").count() == 2, "{out}");
}

#[test]
fn when_on_an_attribute_is_when_it_happens_not_when_it_holds() {
    let f = fixture();
    remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "lives_in", "value": "Lisbon",
            "when": "2099-01-01", "text": "User lives in Lisbon"}]}),
    )
    .unwrap();
    // The value holds now, even though the thing it describes is in the future.
    let found = recall(&f, json!({"query": "Lisbon"})).unwrap();
    assert!(found.contains("User lives in Lisbon"), "{found}");
    assert!(found.contains("(future: 2099-01-01)"), "{found}");
    assert!(!found.contains("no longer current"), "{found}");
}

#[test]
fn an_existing_entity_is_found_before_a_new_one_is_made() {
    let f = fixture();
    remember(
        &f,
        json!({"space": "user", "facts": [{"kind": "statement", "text": "Anna is the user's sister",
            "mentions": [{"key": "Anna", "kind": "person"}]}]}),
    )
    .unwrap();
    remember(
        &f,
        json!({"facts": [{"kind": "statement", "text": "Anna reviews the design",
            "mentions": [{"key": "Anna", "kind": "person"}]}]}),
    )
    .unwrap();
    let project_space = f.mem.space_named("tessar").unwrap().id;
    let person = f.mem.kind_named(project_space, "person").unwrap();
    assert!(f.mem.find_entity(project_space, person, "Anna").is_none());
    let list = about(&f, json!({"entity": {"key": "Anna", "kind": "person"}})).unwrap();
    assert!(
        list.contains("sister") && list.contains("reviews the design"),
        "{list}"
    );
}

#[test]
fn a_user_statement_appears_in_about_user() {
    let f = fixture();
    remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "statement", "text": "User dislikes long meetings"}]}),
    )
    .unwrap();
    let list = about(&f, json!({"entity": user()})).unwrap();
    assert!(list.contains("User dislikes long meetings"), "{list}");
}

#[test]
fn a_project_statement_appears_in_about_the_project() {
    let f = fixture();
    remember(
        &f,
        json!({"facts": [{
            "kind": "statement", "text": "The journal is append-only"}]}),
    )
    .unwrap();
    let list = about(&f, json!({"entity": {"key": "tessar", "kind": "project"}})).unwrap();
    assert!(list.contains("The journal is append-only"), "{list}");
    assert!(list.contains("in space `tessar`"), "{list}");
}

#[test]
fn a_user_attribute_in_the_project_space_appears_in_both() {
    let f = fixture();
    remember(
        &f,
        json!({"facts": [{
            "kind": "attribute", "subject": user(), "predicate": "prefers",
            "value": "tabs", "text": "User prefers tabs in this repository"}]}),
    )
    .unwrap();
    let of_user = about(&f, json!({"entity": user()})).unwrap();
    assert!(of_user.contains("User prefers tabs"), "{of_user}");
    let of_project = about(&f, json!({"entity": {"key": "tessar", "kind": "project"}})).unwrap();
    assert!(of_project.contains("User prefers tabs"), "{of_project}");
}

#[test]
fn an_explicit_mention_is_not_duplicated() {
    let f = fixture();
    remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "statement", "text": "User likes tea",
            "mentions": [user()]}]}),
    )
    .unwrap();
    let list = about(&f, json!({"entity": user()})).unwrap();
    assert!(list.contains("1 fact(s)"), "{list}");
    let user_space = f.mem.space_named("user").unwrap().id;
    let person = f.mem.kind_named(user_space, "person").unwrap();
    let entity = f.mem.find_entity(user_space, person, "user").unwrap();
    let facts = f
        .mem
        .facts_about(entity.id, tessar_core::store::View::Current);
    assert_eq!(facts.len(), 1);
    assert_eq!(facts[0].mentions, vec![entity.id]);
}

fn statement(f: &Fixture, text: &str) -> String {
    handle(&remember(f, json!({"facts": [{"kind": "statement", "text": text}]})).unwrap())
}

fn project() -> serde_json::Value {
    json!({"key": "tessar", "kind": "project"})
}

#[test]
fn handles_start_recall_and_about_lines() {
    let f = fixture();
    let h = statement(&f, "The journal is append only");
    let found = recall(&f, json!({"query": "journal"})).unwrap();
    assert!(
        found.starts_with(&format!("1. {h} [2026-11-08] [tessar]")),
        "{found}"
    );
    let listed = about(&f, json!({"entity": project()})).unwrap();
    assert!(
        listed.contains(&format!("\n- {h} [2026-11-08] [tessar] The journal")),
        "{listed}"
    );
}

#[test]
fn closing_a_statement_keeps_it_in_history_and_as_of() {
    let f = fixture();
    let h = statement(&f, "The team uses Postgres for storage");
    f.clock.advance(2 * DAY_MS);
    let out = update(&f, json!({"fact": h, "reason": "changed"})).unwrap();
    assert_eq!(out, format!("closed: {h} (true until 2026-11-10)"));

    let listed = about(&f, json!({"entity": project()})).unwrap();
    assert!(!listed.contains("Postgres"), "{listed}");
    let hist = about(&f, json!({"entity": project(), "history": true})).unwrap();
    assert!(
        hist.contains("Postgres") && hist.contains("until 2026-11-10"),
        "{hist}"
    );
    assert!(
        recall(&f, json!({"query": "Postgres"}))
            .unwrap()
            .contains("Nothing found")
    );
    let then = recall(&f, json!({"query": "Postgres", "as_of": "2026-11-09"})).unwrap();
    assert!(then.contains("Postgres"), "{then}");
}

#[test]
fn since_dates_the_end() {
    let f = fixture();
    let h = statement(&f, "The team uses Postgres for storage");
    f.clock.advance(5 * DAY_MS);
    let out = update(
        &f,
        json!({"fact": h, "reason": "changed", "since": "2026-11-10"}),
    )
    .unwrap();
    assert!(out.contains("true until 2026-11-10"), "{out}");
    // Not true on the day it ended, true the day before.
    let on = recall(&f, json!({"query": "Postgres", "as_of": "2026-11-10"})).unwrap();
    assert!(on.contains("Nothing found"), "{on}");
    let before = recall(&f, json!({"query": "Postgres", "as_of": "2026-11-09"})).unwrap();
    assert!(before.contains("Postgres"), "{before}");
}

#[test]
fn correcting_an_attribute_with_a_new_value() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "lives_in",
            "value": "Lisbon", "text": "User lives in Lisbon"}]}),
    )
    .unwrap();
    let h = handle(&out);
    f.clock.advance(DAY_MS);
    let out = update(
        &f,
        json!({"fact": h, "reason": "wrong", "value": "Porto", "text": "User lives in Porto"}),
    )
    .unwrap();
    assert!(
        out.starts_with(&format!("corrected: {h} was never true. Replaced by: ")),
        "{out}"
    );
    assert!(out.contains("User lives in Porto"), "{out}");

    let now = recall(
        &f,
        json!({"query": "where does the user live", "space": "user"}),
    )
    .unwrap();
    assert!(now.contains("User lives in Porto"), "{now}");
    // A corrected version was never true, not even on its own date.
    let then = recall(&f, json!({"query": "Lisbon", "as_of": "2026-11-08"})).unwrap();
    assert!(!then.contains("User lives in Lisbon"), "{then}");
    let hist = about(&f, json!({"entity": user(), "history": true})).unwrap();
    assert!(
        hist.contains("User lives in Lisbon") && hist.contains("corrected"),
        "{hist}"
    );
}

#[test]
fn a_change_with_a_replacement_supersedes() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "likes",
            "predicate_description": "something the subject likes", "value": "tea",
            "text": "User likes tea"}]}),
    )
    .unwrap();
    let h = handle(&out);
    f.clock.advance(DAY_MS);
    let out = update(
        &f,
        json!({"fact": h, "reason": "changed", "value": "coffee", "text": "User likes coffee"}),
    )
    .unwrap();
    assert!(out.starts_with("superseded: "), "{out}");
    assert!(
        out.contains("User likes coffee")
            && out.contains(&format!("{h} was true until 2026-11-09")),
        "{out}"
    );
    // A change keeps the old version true on its own date.
    let then = recall(&f, json!({"query": "User likes", "as_of": "2026-11-08"})).unwrap();
    assert!(then.contains("User likes tea"), "{then}");
}

#[test]
fn replacing_a_statement_text_gives_a_new_handle() {
    let f = fixture();
    let h = statement(&f, "The release is planned for March");
    f.clock.advance(DAY_MS);
    let out = update(
        &f,
        json!({"fact": h, "reason": "changed", "text": "The release is planned for May"}),
    )
    .unwrap();
    assert!(out.starts_with("superseded: "), "{out}");
    let new = handle(&out);
    assert_ne!(new, h);
    let found = recall(&f, json!({"query": "release"})).unwrap();
    assert!(
        found.contains(&format!("{new} [")) && found.contains("planned for May"),
        "{found}"
    );
    assert!(!found.contains("planned for March"), "{found}");
    // Same text again changes nothing.
    let same = update(
        &f,
        json!({"fact": new, "reason": "changed", "text": "The release is planned for May"}),
    )
    .unwrap();
    assert!(same.starts_with("unchanged"), "{same}");
}

#[test]
fn unknown_and_malformed_handles_are_errors() {
    let f = fixture();
    statement(&f, "Some note");
    let err = update(&f, json!({"fact": "f9999", "reason": "wrong"})).unwrap_err();
    assert_eq!(err, "no fact f9999");
    for bad in ["12", "fx", "", "f-1", "l3"] {
        let err = update(&f, json!({"fact": bad, "reason": "wrong"})).unwrap_err();
        assert!(err.contains("not a handle"), "{bad}: {err}");
    }
}

#[test]
fn updating_a_closed_fact_points_to_the_current_version() {
    let f = fixture();
    let old = statement(&f, "The release is planned for March");
    f.clock.advance(DAY_MS);
    let new = handle(
        &update(
            &f,
            json!({"fact": old, "reason": "changed", "text": "The release is planned for May"}),
        )
        .unwrap(),
    );
    let err = update(&f, json!({"fact": old, "reason": "wrong"})).unwrap_err();
    assert_eq!(
        err,
        format!("{old} is already closed; the current version is {new}. Update that one")
    );
    // A fact closed without a successor has nothing to point to.
    update(&f, json!({"fact": new, "reason": "wrong"})).unwrap();
    let err = update(&f, json!({"fact": new, "reason": "wrong"})).unwrap_err();
    assert!(err.contains("no current version"), "{err}");
}

#[test]
fn bad_update_input_is_explained() {
    let f = fixture();
    let h = statement(&f, "The release is planned for March");
    for (args, needle) in [
        (
            json!({"fact": h, "reason": "wrong", "since": "2026-11-09"}),
            "`since` goes with",
        ),
        (
            json!({"fact": h, "reason": "changed", "since": "soon"}),
            "`since`",
        ),
        (
            json!({"fact": h, "reason": "changed", "since": "2026-11-01"}),
            "before the fact became true",
        ),
        (
            json!({"fact": h, "reason": "changed", "when": "tomorrow", "text": "x"}),
            "`when`",
        ),
        (
            json!({"fact": h, "reason": "changed", "value": "x"}),
            "`value` is for attributes",
        ),
    ] {
        let err = update(&f, args).unwrap_err();
        assert!(err.contains(needle), "{needle}: {err}");
    }
    // Nothing above changed the fact.
    assert!(
        recall(&f, json!({"query": "release"}))
            .unwrap()
            .contains("March")
    );
}

#[test]
fn an_attribute_replacement_keeps_subject_and_predicate() {
    let f = fixture();
    let out = remember(
        &f,
        json!({"space": "user", "facts": [{
            "kind": "attribute", "subject": user(), "predicate": "lives_in",
            "value": "Lisbon", "text": "User lives in Lisbon"}]}),
    )
    .unwrap();
    // Only text: the value is the same, so no new version.
    let out = update(
        &f,
        json!({"fact": handle(&out), "reason": "changed", "text": "User is based in Lisbon"}),
    )
    .unwrap();
    assert!(
        out.starts_with("unchanged") && out.contains("new `value`"),
        "{out}"
    );
}

#[test]
fn a_replacement_gets_the_default_mention_once() {
    let f = fixture();
    // Written before auto-mentions existed: no mentions at all.
    let done = f
        .mem
        .remember(Remember {
            space: f.mem.space_named("user").unwrap().id,
            origin: Origin::Asserted {
                by: Key::new("test").unwrap(),
            },
            episode: None,
            facts: vec![FactDraft::new(BodyDraft::Statement {
                text: "User prefers tea".into(),
                when: None,
            })],
        })
        .unwrap();
    let old = done.facts[0].fact.to_string();
    assert!(
        !about(&f, json!({"entity": user()}))
            .unwrap()
            .contains("prefers tea")
    );
    f.clock.advance(DAY_MS);
    let out = update(
        &f,
        json!({"fact": old, "reason": "changed", "text": "User prefers coffee"}),
    )
    .unwrap();
    let new = handle(&out);
    let listed = about(&f, json!({"entity": user()})).unwrap();
    assert!(
        listed.contains(&format!("{new} ")) && listed.contains("prefers coffee"),
        "{listed}"
    );
    let id = f.mem.fact(done.facts[0].fact).unwrap().next().unwrap();
    assert_eq!(f.mem.fact(id).unwrap().mentions.len(), 1);
    // Updating again does not add a second one.
    let out = update(
        &f,
        json!({"fact": new, "reason": "changed", "text": "User prefers juice"}),
    )
    .unwrap();
    let last = f.mem.fact(f.mem.fact(id).unwrap().next().unwrap()).unwrap();
    assert!(out.contains("juice"), "{out}");
    assert_eq!(last.mentions.len(), 1);
}

// ---- redaction ------------------------------------------------------

fn remember_statement(f: &Fixture, text: &str) -> String {
    let out = remember(f, json!({"facts": [{"kind": "statement", "text": text}]})).unwrap();
    handle(&out)
}

#[test]
fn redacting_a_statement_removes_it_from_every_read() {
    let f = fixture();
    let secret = remember_statement(&f, "The deploy token is zebracrossing99");
    remember_statement(&f, "The journal uses JSON lines");

    let out = update(&f, json!({"fact": secret, "reason": "redact"})).unwrap();
    assert_eq!(
        out,
        format!(
            "redacted: {secret} (content removed from memory; run `tessar purge` to erase it \
             from the journal file on disk)"
        )
    );

    let found = recall(&f, json!({"query": "zebracrossing99 deploy token"})).unwrap();
    assert!(!found.contains("zebracrossing99"), "{found}");
    assert!(!found.contains(&format!("{secret} ")), "{found}");
    let rendered = f
        .api
        .recall_rendered(
            serde_json::from_value::<RecallArgs>(json!({"query": "zebracrossing99"})).unwrap(),
        )
        .unwrap();
    // What the hooks read: no hit for the redacted fact.
    let hits = rendered.structured["hits"].as_array().unwrap();
    assert!(hits.iter().all(|h| h["id"] != json!(secret)), "{hits:?}");

    let project = about(&f, json!({"entity": {"key": "tessar", "kind": "project"}})).unwrap();
    assert!(!project.contains("zebracrossing99"), "{project}");
    assert!(project.contains("JSON lines"), "{project}");
    let hist = about(
        &f,
        json!({"entity": {"key": "tessar", "kind": "project"}, "history": true}),
    )
    .unwrap();
    assert!(!hist.contains("zebracrossing99"), "{hist}");
}

#[test]
fn a_redacted_version_shows_in_history_as_redacted() {
    let f = fixture();
    let write = |city: &str| {
        remember(
            &f,
            json!({"space": "user", "facts": [{
                "kind": "attribute", "subject": user(), "predicate": "lives_in",
                "value": city, "text": format!("User lives in {city}")}]}),
        )
        .unwrap()
    };
    let boston = handle(&write("Boston"));
    f.clock.advance(DAY_MS);
    write("Denver");

    // The earlier version is closed; redaction still reaches it.
    let out = update(&f, json!({"fact": boston, "reason": "redact"})).unwrap();
    assert!(out.starts_with(&format!("redacted: {boston}")), "{out}");

    let hist = about(&f, json!({"entity": user(), "history": true})).unwrap();
    assert!(!hist.contains("Boston"), "{hist}");
    assert!(hist.contains("[redacted, version 1]"), "{hist}");
    assert!(hist.contains("User lives in Denver"), "{hist}");

    let now = about(&f, json!({"entity": user()})).unwrap();
    assert!(
        !now.contains("redacted") && !now.contains("Boston"),
        "{now}"
    );
    assert!(!now.contains("earlier:"), "{now}");
}

#[test]
fn redact_takes_only_the_fact() {
    let f = fixture();
    let id = remember_statement(&f, "The password is hunter2hunter2");
    for (field, value) in [
        ("text", "new text"),
        ("value", "x"),
        ("when", "2026-01-01"),
        ("since", "2026-01-01"),
    ] {
        let err = update(&f, json!({"fact": id, "reason": "redact", field: value})).unwrap_err();
        assert!(
            err.contains(&format!("`{field}`")) && err.contains("only `fact`"),
            "{err}"
        );
    }
    // Nothing was redacted by the refused calls.
    let found = recall(&f, json!({"query": "hunter2hunter2 password"})).unwrap();
    assert!(found.contains("hunter2hunter2"), "{found}");
}

#[test]
fn redacting_twice_explains_itself() {
    let f = fixture();
    let id = remember_statement(&f, "An api key lives in the vault");
    update(&f, json!({"fact": id, "reason": "redact"})).unwrap();
    let err = update(&f, json!({"fact": id, "reason": "redact"})).unwrap_err();
    assert!(
        err.contains("already redacted") && err.contains("tessar purge"),
        "{err}"
    );
    let err = update(&f, json!({"fact": id, "reason": "changed"})).unwrap_err();
    assert!(err.contains("redacted"), "{err}");
    let err = update(&f, json!({"fact": "f999", "reason": "redact"})).unwrap_err();
    assert!(err.contains("no fact"), "{err}");
}

#[test]
fn dates_follow_the_calendar_zone_not_utc() {
    use chrono::FixedOffset;
    let mut f = fixture();
    // 2026-11-08T22:00Z is already the 9th at UTC+3.
    f.clock.advance(10 * 3_600_000);
    f.api = Tessar::bootstrap(f.mem.clone(), f.clock.clone(), "tessar", &|w| panic!("{w}"))
        .unwrap()
        .with_calendar(Calendar::Fixed(FixedOffset::east_opt(3 * 3600).unwrap()));
    remember(
        &f,
        json!({"facts": [{"kind": "event", "text": "Quarterly planning session",
            "when": "2026-11-09"}]}),
    )
    .unwrap();
    let out = recall(&f, json!({"query": "Quarterly planning session"})).unwrap();
    assert!(out.contains("(now: 2026-11-09)"), "{out}");
    assert!(!out.contains("future"), "{out}");
    assert!(!out.contains("2026-11-08"), "{out}");
}

fn lesson(f: &Fixture, v: serde_json::Value) -> Result<String, String> {
    f.api
        .lesson(serde_json::from_value::<LessonArgs>(v).unwrap())
}

fn lessons_topic(space: &str) -> serde_json::Value {
    json!({"entity": {"key": "lessons", "kind": "topic", "space": space}})
}

#[test]
fn lesson_is_a_dated_statement_about_the_lessons_topic() {
    let f = fixture();
    let out = lesson(
        &f,
        json!({"text": "  Before declaring a bug in the cache, read its key.  "}),
    )
    .unwrap();
    assert!(out.contains("created"), "{out}");
    let h = handle(&out);
    let list = about(&f, lessons_topic("project")).unwrap();
    assert!(
        list.contains("Lesson (2026-11-08): Before declaring a bug in the cache, read its key."),
        "{list}"
    );
    assert!(list.contains(&h), "{list}");
    // Also reachable by the automatic mention of the project.
    let by_project = about(&f, json!({"entity": {"key": "tessar", "kind": "project"}})).unwrap();
    assert!(by_project.contains("Lesson (2026-11-08)"), "{by_project}");
}

#[test]
fn lesson_does_not_double_the_prefix() {
    let f = fixture();
    lesson(
        &f,
        json!({"text": "Lesson (2026-10-01): When X fails, check Y."}),
    )
    .unwrap();
    let list = about(&f, lessons_topic("project")).unwrap();
    assert!(
        list.contains("Lesson (2026-10-01): When X fails, check Y."),
        "{list}"
    );
    assert!(!list.contains("Lesson (2026-11-08)"), "{list}");
    assert!(!list.contains("): Lesson ("), "{list}");
}

#[test]
fn lesson_in_the_user_space_and_with_extra_mentions() {
    let f = fixture();
    let out = lesson(
        &f,
        json!({"text": "Before editing settings, ask.", "space": "user",
               "mentions": [{"key": "Claude Code", "kind": "item"}]}),
    )
    .unwrap();
    assert!(out.contains("space `user`"), "{out}");
    let list = about(&f, lessons_topic("user")).unwrap();
    assert!(list.contains("Before editing settings, ask."), "{list}");
    assert!(list.contains("[user]"), "{list}");
    let tool = about(
        &f,
        json!({"entity": {"key": "Claude Code", "kind": "item", "space": "user"}}),
    )
    .unwrap();
    assert!(tool.contains("Before editing settings, ask."), "{tool}");
    // Not in the project space.
    let project = about(&f, lessons_topic("project")).unwrap();
    assert!(!project.contains("Before editing settings"), "{project}");
}

#[test]
fn an_empty_lesson_is_refused_and_names_its_own_tool() {
    let f = fixture();
    let refused =
        remember(&f, json!({"facts": [{"kind": "statement", "text": "  "}]})).unwrap_err();
    for text in ["   ", "", "Lesson (2026-01-03):", "Lesson (2026-01-03):  "] {
        let err = lesson(&f, json!({"text": text})).unwrap_err();
        assert_eq!(
            err,
            refused
                .replace("`remember`", "`lesson`")
                .replace("fact 1: ", "")
        );
        assert!(
            err.contains("call `lesson` again") && !err.contains("remember"),
            "{err}"
        );
    }
    assert!(
        !about(&f, lessons_topic("project"))
            .unwrap_or_default()
            .contains("Lesson (")
    );
}

#[test]
fn loose_prefixes_get_the_date_added() {
    let f = fixture();
    lesson(&f, json!({"text": "Lesson (from review): check Y"})).unwrap();
    lesson(&f, json!({"text": "Lesson ("})).unwrap();
    let list = about(&f, lessons_topic("project")).unwrap();
    assert!(
        list.contains("Lesson (2026-11-08): Lesson (from review): check Y"),
        "{list}"
    );
    assert!(list.contains("Lesson (2026-11-08): Lesson ("), "{list}");
}

#[test]
fn the_lessons_topic_follows_the_lessons_space_in_either_order() {
    // Project lesson first, then a user one, then another project one.
    let f = fixture();
    lesson(&f, json!({"text": "Project one."})).unwrap();
    let out = lesson(&f, json!({"text": "User one.", "space": "user"})).unwrap();
    assert!(out.contains("space `user`"), "{out}");
    lesson(&f, json!({"text": "Project two."})).unwrap();
    let user = about(&f, lessons_topic("user")).unwrap();
    assert!(
        user.contains("User one.") && !user.contains("Project"),
        "{user}"
    );
    let project = about(&f, lessons_topic("project")).unwrap();
    assert!(
        project.contains("Project one.")
            && project.contains("Project two.")
            && !project.contains("User one."),
        "{project}"
    );
    // The reverse order, on a fresh memory.
    let g = fixture();
    lesson(&g, json!({"text": "User first.", "space": "user"})).unwrap();
    let out = lesson(&g, json!({"text": "Project after."})).unwrap();
    assert!(out.contains("space `tessar`"), "{out}");
    let user = about(&g, lessons_topic("user")).unwrap();
    assert!(
        user.contains("User first.") && !user.contains("Project after."),
        "{user}"
    );
    let project = about(&g, lessons_topic("project")).unwrap();
    assert!(
        project.contains("Project after.") && !project.contains("User first."),
        "{project}"
    );
}

#[test]
fn the_date_is_the_calendars_day_not_the_utc_day() {
    use chrono::FixedOffset;
    let f = fixture();
    // 23:30 UTC on 2026-11-08 is already the 9th at +03:00.
    f.clock.set(Timestamp::from_millis(
        days_from_civil(2026, 11, 8) * DAY_MS + 23 * 3_600_000 + 1_800_000,
    ));
    let api = Tessar::bootstrap(f.mem.clone(), f.clock.clone(), "tessar", &|w| panic!("{w}"))
        .unwrap()
        .with_calendar(Calendar::Fixed(FixedOffset::east_opt(3 * 3600).unwrap()));
    api.lesson(serde_json::from_value(json!({"text": "Near midnight."})).unwrap())
        .unwrap();
    let list = about(&f, lessons_topic("project")).unwrap();
    assert!(
        list.contains("Lesson (2026-11-09): Near midnight."),
        "{list}"
    );
}

fn expand(f: &Fixture, handles: serde_json::Value) -> Result<tessar_mcp::api::Rendered, String> {
    f.api.expand_rendered(
        serde_json::from_value::<ExpandArgs>(json!({ "handles": handles })).unwrap(),
    )
}

#[test]
fn expand_returns_facts_in_the_order_asked_in_recalls_line_format() {
    let f = fixture();
    let a = handle(
        &remember(
            &f,
            json!({"facts": [{"kind": "statement", "text": "Alpha deploys on Fridays"}]}),
        )
        .unwrap(),
    );
    let b = handle(
        &remember(
            &f,
            json!({"facts": [{"kind": "statement", "text": "Beta ships on Mondays"}]}),
        )
        .unwrap(),
    );
    let r = expand(&f, json!([b, a])).unwrap();
    assert_eq!(
        r.text,
        format!(
            "- {b} [2026-11-08] [tessar] Beta ships on Mondays\n- {a} [2026-11-08] [tessar] Alpha deploys on Fridays"
        )
    );
    let hits = r.structured["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0]["id"], b.as_str());
    assert_eq!(hits[0]["text"], "Beta ships on Mondays");
    assert_eq!(hits[0]["space"], "tessar");
    assert_eq!(hits[0]["current"], true);
    // The line is the one recall prints, without the numbering and `found by`.
    let recalled = recall(&f, json!({"query": "Alpha deploys on Fridays", "limit": 1})).unwrap();
    assert!(recalled.contains(&format!(
        "{a} [2026-11-08] [tessar] Alpha deploys on Fridays"
    )));
    // Spaces and repeats: one line per fact, a handle repeated once.
    assert_eq!(expand(&f, json!([a, a])).unwrap().text.lines().count(), 1);
}

#[test]
fn expand_shows_current_and_earlier_versions_like_recall() {
    let f = fixture();
    remember(
        &f,
        json!({"facts": [{"kind": "attribute", "subject": user(), "predicate": "lives_in",
            "value": "Berlin", "text": "User lives in Berlin"}]}),
    )
    .unwrap();
    f.clock.set(Timestamp::from_millis(
        days_from_civil(2026, 11, 9) * DAY_MS,
    ));
    let out = remember(
        &f,
        json!({"facts": [{"kind": "attribute", "subject": user(), "predicate": "lives_in",
            "value": "Oslo", "text": "User lives in Oslo"}]}),
    )
    .unwrap();
    let current = handle(&out);
    let r = expand(&f, json!([current])).unwrap();
    assert!(
        r.text
            .contains("User lives in Oslo [current; earlier: Berlin (2026-11-08)]"),
        "{}",
        r.text
    );
    // The closed version reads as no longer current.
    let old = expand(&f, json!(["f0"])).unwrap();
    assert!(old.text.contains("no longer current"), "{}", old.text);
}

#[test]
fn expand_names_what_it_cannot_read_and_fails_only_on_a_bad_list() {
    let f = fixture();
    let a = handle(
        &remember(
            &f,
            json!({"facts": [{"kind": "statement", "text": "The api key is hunter2"}]}),
        )
        .unwrap(),
    );
    let kept = handle(
        &remember(
            &f,
            json!({"facts": [{"kind": "statement", "text": "Alpha deploys on Fridays"}]}),
        )
        .unwrap(),
    );
    update(&f, json!({"fact": a, "reason": "redact"})).unwrap();
    let r = expand(&f, json!([a, "f999", "nonsense", kept])).unwrap();
    let lines: Vec<&str> = r.text.lines().collect();
    assert_eq!(lines.len(), 4, "{}", r.text);
    assert_eq!(lines[0], format!("- {a}: redacted"));
    assert_eq!(lines[1], "- f999: not found");
    assert!(lines[2].contains("not a handle"), "{}", lines[2]);
    assert!(lines[3].contains("Alpha deploys on Fridays"));
    assert!(!r.text.contains("hunter2"));
    assert_eq!(r.structured["hits"].as_array().unwrap().len(), 1);

    assert!(expand(&f, json!([])).unwrap_err().contains("empty"));
    let many: Vec<String> = (0..21).map(|n| format!("f{n}")).collect();
    assert!(expand(&f, json!(many)).unwrap_err().contains("at most 20"));
    let twenty: Vec<String> = (0..20).map(|n| format!("f{n}")).collect();
    assert!(expand(&f, json!(twenty)).is_ok());
}

#[test]
fn expand_marks_a_statement_that_is_no_longer_current() {
    let f = fixture();
    let old = handle(
        &remember(
            &f,
            json!({"facts": [{"kind": "statement", "text": "Alpha deploys on Fridays"}]}),
        )
        .unwrap(),
    );
    let wrong = handle(
        &remember(
            &f,
            json!({"facts": [{"kind": "statement", "text": "Beta ships on Mondays"}]}),
        )
        .unwrap(),
    );
    let out = update(
        &f,
        json!({"fact": old, "reason": "changed", "text": "Alpha deploys on Thursdays"}),
    )
    .unwrap();
    let new = handle(&out.replace(&old, ""));
    update(&f, json!({"fact": wrong, "reason": "wrong"})).unwrap();
    let r = expand(&f, json!([old, new, wrong])).unwrap();
    let lines: Vec<&str> = r.text.lines().collect();
    assert!(
        lines[0].ends_with(&format!(
            "Alpha deploys on Fridays [no longer current; now {new}]"
        )),
        "{}",
        r.text
    );
    assert!(
        lines[1].ends_with("Alpha deploys on Thursdays"),
        "{}",
        r.text
    );
    assert!(
        lines[2].ends_with("Beta ships on Mondays [no longer current]"),
        "{}",
        r.text
    );
    assert_eq!(
        r.structured["hits"][0]["text"],
        format!("Alpha deploys on Fridays [no longer current; now {new}]")
    );
}
