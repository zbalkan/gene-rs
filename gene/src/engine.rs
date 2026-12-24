use std::{
    borrow::Cow,
    collections::{BTreeMap, HashSet},
};

use hashbrown::HashMap;
use serde::{Deserialize, Serialize};

use regex_automata::{
    hybrid::dfa::{Cache, OverlappingState, DFA},
    nfa::thompson,
    Anchored, Input, MatchKind,
};

use crate::{
    compiler,
    rules::{
        self, bound_severity,
        matcher::{DirectMatch, Match, SetOutcome},
        CompiledRule, Decision,
    },
    Compiler, Event, FieldNameIterator, FieldValue, XPath,
};

/// Fields with at least this many end-anchored regex operands, over all
/// rules, are matched with one automaton per scan instead of one regex per
/// operand. Below it, single regexes with their literal prefilters are as
/// fast or faster (measured on the DIGISQUAD patterns).
const MIN_SET_PATTERNS: usize = 8;

/// Upper bound of the lazy DFA cache of one field set. Real exec paths need
/// about 250 KiB; lists of thousands of distinct near-miss elements need
/// up to 6 MiB, and beyond the bound the DFA clears its cache and goes on,
/// slower but still in linear time.
const SET_CACHE_CAPACITY: usize = 8 << 20;

/// The end-anchored regex operands of all rules on one field, matched
/// together.
///
/// Each pattern can only match at the end of the value (it ends with `$`
/// in every alternative), so one reverse search anchored at the end decides
/// all of them at once and reads only the suffix the patterns can match:
/// this is how the regex crate itself runs one such pattern. A forward
/// multi-pattern search would read the whole value instead and is, on
/// crafted long paths, several orders of magnitude slower.
#[derive(Debug, Clone)]
struct FieldSet {
    path: XPath,
    dfa: DFA,
}

/// Whether every match of `pattern` ends at the end of the haystack
fn is_end_anchored(pattern: &str) -> bool {
    regex_syntax::ParserBuilder::new()
        .build()
        .parse(pattern)
        .map(|h| {
            h.properties()
                .look_set_suffix()
                .contains(regex_syntax::hir::Look::End)
        })
        .unwrap_or(false)
}

fn build_reverse_dfa(patterns: &[String]) -> Option<DFA> {
    DFA::builder()
        .configure(
            DFA::config()
                .match_kind(MatchKind::All)
                .cache_capacity(SET_CACHE_CAPACITY)
                // patterns with \b build too; the search reports an error
                // on non-ASCII input and the operands are evaluated one by one
                .unicode_word_boundary(true),
        )
        .thompson(thompson::Config::new().reverse(true))
        .build_many(patterns)
        .ok()
}

use crate::FieldGetter;
use gene_derive::FieldGetter;

/// Structure holding information about the detection rules matching the [`Event`].
#[derive(Debug, Default, FieldGetter, Serialize, Deserialize, Clone, PartialEq)]
pub struct Detection<'s> {
    /// Union of the rule names matching the event
    #[getter(skip)]
    pub rules: HashSet<Cow<'s, str>>,
    /// Union of tags defined in the rules matching the event
    #[getter(skip)]
    #[serde(skip_serializing_if = "HashSet::is_empty")]
    pub tags: HashSet<Cow<'s, str>>,
    /// Union of attack ids defined in the rules matching the event
    #[getter(skip)]
    #[serde(skip_serializing_if = "HashSet::is_empty")]
    pub attack: HashSet<Cow<'s, str>>,
    /// Union of actions defined in the rules matching the event
    #[getter(skip)]
    #[serde(skip_serializing_if = "HashSet::is_empty")]
    pub actions: HashSet<Cow<'s, str>>,
    /// Sum of all matching rules' severity (bounded to [MAX_SEVERITY](rules::MAX_SEVERITY))
    pub severity: u8,
}

/// Structure holding information about filters matching the [`Event`]
#[derive(Debug, Default, FieldGetter, Serialize, Deserialize, Clone, PartialEq)]
pub struct Filter<'s> {
    /// Union of the rule names matching the event
    #[getter(skip)]
    pub rules: HashSet<Cow<'s, str>>,
    /// Union of tags defined in the rules matching the event
    #[getter(skip)]
    #[serde(skip_serializing_if = "HashSet::is_empty")]
    pub tags: HashSet<Cow<'s, str>>,
    /// Union of actions defined in the rules matching the event
    #[getter(skip)]
    #[serde(skip_serializing_if = "HashSet::is_empty")]
    pub actions: HashSet<Cow<'s, str>>,
}

/// Enum representing the decision state for filters and detections.
#[derive(Debug)]
pub enum ScanDecision<'s, T>
where
    T: Default,
{
    /// Exclude decision variant.
    ///
    /// When a component is excluded, it may optionally include the name of the excluding
    /// rule.
    Exclude(Option<Cow<'s, str>>),

    /// Include decision variant.
    ///
    /// When a component is included, this variant contains data containing inclusion
    /// information.
    Include(T),
}

impl<'s, T> ScanDecision<'s, T>
where
    T: Default,
{
    #[inline]
    fn default_exclude() -> Self {
        Self::Exclude(None)
    }

    #[inline]
    fn exclude(&mut self, s: &'s str) {
        *self = Self::Exclude(Some(Cow::Borrowed(s)))
    }

    #[inline]
    fn get_include_or_insert_default(&mut self) -> Option<&mut T> {
        match self {
            Self::Include(i) => Some(i),
            Self::Exclude(None) => {
                *self = Self::Include(T::default());
                let Self::Include(i) = self else {
                    unreachable!("Exclude variant should never be in this state")
                };
                Some(i)
            }
            Self::Exclude(Some(_)) => None,
        }
    }

    /// Consumes the decision and returns the included data if this is an `Include` variant.
    ///
    /// Returns `None` if this is an `Exclude` variant. This method consumes `self`,
    /// transferring ownership of the included data to the caller.
    #[inline]
    pub fn take_include(self) -> Option<T> {
        match self {
            Self::Include(i) => Some(i),
            _ => None,
        }
    }

    /// Returns a reference to the included data if this is an `Include` variant.
    ///
    /// Returns `None` if this is an `Exclude` variant. This is a non-consuming
    /// method that provides borrowed access to the included data.
    #[inline]
    pub fn get_include(&self) -> Option<&T> {
        match self {
            Self::Include(i) => Some(i),
            _ => None,
        }
    }

    /// Returns a reference to the exclude reason if this is an `Exclude` variant.
    ///
    /// Returns `None` if this is an `Include` variant. The returned value is
    /// an `Option<&Option<Cow<'_, str>>>` representing the optional exclusion rule.
    #[inline]
    pub fn get_exclude(&self) -> Option<&Option<Cow<'_, str>>> {
        match self {
            Self::Exclude(i) => Some(i),
            _ => None,
        }
    }

    /// Returns `true` if this is an `Include` variant.
    #[inline]
    pub fn is_include(&self) -> bool {
        matches!(self, Self::Include(_))
    }

    /// Returns `true` if this is an `Exclude` variant.
    #[inline]
    pub fn is_exclude(&self) -> bool {
        matches!(self, Self::Exclude(_))
    }

    /// Returns `true` if this is an `Exclude` variant with no specific rule.
    ///
    /// This indicates a default exclusion where `Exclude(None)` was used,
    /// distinguishing it from exclusions from a specific exclusion rule.
    #[inline]
    pub fn is_default_exclude(&self) -> bool {
        matches!(self, Self::Exclude(None))
    }
}

/// Structure representing the result of an [`Event`] scanned by the [`Engine`].
///
/// The `ScanResult` contains the outcome of scanning an event against all loaded rules,
/// including both detection and filter rule matches. It uses [`ScanDecision`] to track
/// whether the decision state implemented by the rules.
///
/// # Type Parameters
///
/// - `'s`: Lifetime parameter for borrowed data from the original event and rules
///
/// # Fields
///
/// - `filter`: Filter rule scan decision and data
/// - `detection`: Detection rule scan decision and data
///
/// # Usage
///
/// This struct is returned by [`Engine::scan()`] and provides access to all matching
/// rules, their metadata (tags, actions, attack IDs), and severity information.
#[derive(Debug)]
pub struct ScanResult<'s> {
    /// Filter rule scan decision and data.
    ///
    /// Contains the decision (include/exclude) and associated filter data for
    /// any filter rules that matched the scanned event.
    pub filter: ScanDecision<'s, Filter<'s>>,

    /// Detection rule scan decision and data.
    ///
    /// Contains the decision (include/exclude) and associated detection data for
    /// any detection rules that matched the scanned event.
    pub detection: ScanDecision<'s, Detection<'s>>,
}

impl<'s> ScanResult<'s> {
    fn default_exclude() -> Self {
        Self {
            filter: ScanDecision::<'s, Filter<'s>>::default_exclude(),
            detection: ScanDecision::<'s, Detection<'s>>::default_exclude(),
        }
    }

    #[inline]
    fn update_include(&mut self, r: &'s CompiledRule) {
        // we update matches only if it is not a filter rule
        if r.is_detection() {
            // update matches
            let Some(detections) = self.detection.get_include_or_insert_default() else {
                return;
            };

            detections.rules.insert(Cow::from(&r.name));

            // updating attack info
            if !r.attack.is_empty() {
                r.attack.iter().for_each(|a| {
                    detections.attack.insert(a.into());
                });
            }

            // updating tags info
            if !r.tags.is_empty() {
                r.tags.iter().for_each(|t| {
                    detections.tags.insert(t.into());
                });
            }

            // we update actions
            if !r.actions.is_empty() {
                r.actions.iter().for_each(|a| {
                    detections.actions.insert(a.into());
                });
            }

            // we bound the severity of an event
            detections.severity = bound_severity(detections.severity + r.severity);
        } else if r.is_filter() {
            let Some(filters) = self.filter.get_include_or_insert_default() else {
                return;
            };

            filters.rules.insert(Cow::from(&r.name));

            // updating tags info
            if !r.tags.is_empty() {
                r.tags.iter().for_each(|t| {
                    filters.tags.insert(t.into());
                });
            }

            // we update actions
            if !r.actions.is_empty() {
                r.actions.iter().for_each(|a| {
                    filters.actions.insert(a.into());
                });
            }
        }
    }

    #[inline]
    fn update_exclude(&mut self, r: &'s CompiledRule) {
        if r.is_detection() {
            self.detection.exclude(&r.name);
        } else if r.is_filter() {
            self.filter.exclude(&r.name);
        }
    }

    /// Returns the decision for filter rules in this scan result.
    ///
    /// Returns `Decision::Include` if filter rules are included, or `Decision::Exclude`
    /// if they are excluded from the result.
    #[inline]
    pub fn filter_decision(&self) -> Decision {
        if self.filter.is_include() {
            Decision::Include
        } else {
            Decision::Exclude
        }
    }

    /// Returns the decision for detection rules in this scan result.
    ///
    /// Returns `Decision::Include` if detection rules are included, or `Decision::Exclude`
    /// if they are excluded from the result.
    #[inline]
    pub fn detection_decision(&self) -> Decision {
        if self.detection.is_include() {
            Decision::Include
        } else {
            Decision::Exclude
        }
    }

    /// Returns `true` if this scan result represents the default exclude decision.
    ///
    /// A scan result is considered a default exclude when both detection and filter
    /// decisions are set to exclude their default values.
    #[inline]
    pub fn is_default_exclude(&self) -> bool {
        self.detection.is_default_exclude() && self.filter.is_default_exclude()
    }

    /// Returns `true` if this scan result contains only included filter rules.
    ///
    /// This is `true` when detection rules are excluded and filter rules are included,
    /// indicating that only filter rules matched during scanning.
    #[inline]
    pub fn is_only_filter_include(&self) -> bool {
        self.detection_decision().is_exclude() && self.filter_decision().is_include()
    }

    /// Returns `true` if the scan result includes a filter rule with the given name.
    ///
    /// # Examples
    ///
    /// ```
    /// use gene::{Compiler, Engine};
    ///
    /// let mut compiler = Compiler::new();
    /// compiler.load_rules_from_str(r#"
    /// name: test.filter
    /// type: filter
    /// matches:
    ///     $a: .field == "value"
    /// condition: $a
    /// "#).unwrap();
    ///
    /// let mut engine = Engine::try_from(compiler).unwrap();
    /// // ... scan an event ...
    /// // let scan_result = engine.scan(&event).unwrap();
    /// // assert!(scan_result.includes_filter("test.filter"));
    /// ```
    #[inline]
    pub fn includes_filter<S: AsRef<str>>(&self, name: S) -> bool {
        self.filter
            .get_include()
            .map(|f| f.rules.contains(name.as_ref()))
            .unwrap_or_default()
    }

    /// Returns `true` if the scan result includes a detection rule with the given name.
    ///
    /// # Examples
    ///
    /// ```
    /// use gene::{Compiler, Engine};
    ///
    /// let mut compiler = Compiler::new();
    /// compiler.load_rules_from_str(r#"
    /// name: test.detection
    /// matches:
    ///     $a: .field == "value"
    /// condition: $a
    /// "#).unwrap();
    ///
    /// let mut engine = Engine::try_from(compiler).unwrap();
    /// // ... scan an event ...
    /// // let scan_result = engine.scan(&event).unwrap();
    /// // assert!(scan_result.includes_detection("test.detection"));
    /// ```
    #[inline]
    pub fn includes_detection<S: AsRef<str>>(&self, name: S) -> bool {
        self.detection
            .get_include()
            .map(|d| d.rules.contains(name.as_ref()))
            .unwrap_or_default()
    }

    /// Returns `true` if the scan result includes the specified tag.
    ///
    /// Checks both detection and filter rules for the given tag.
    ///
    /// # Examples
    ///
    /// ```
    /// use gene::{Compiler, Engine};
    ///
    /// let mut compiler = Compiler::new();
    /// compiler.load_rules_from_str(r#"
    /// name: test.rule
    /// meta:
    ///     tags: ["network", "suspicious"]
    /// matches:
    ///     $a: .field == "value"
    /// condition: $a
    /// "#).unwrap();
    ///
    /// let mut engine = Engine::try_from(compiler).unwrap();
    /// // ... scan an event ...
    /// // let scan_result = engine.scan(&event).unwrap();
    /// // assert!(scan_result.includes_tag("network"));
    /// ```
    #[inline]
    pub fn includes_tag<S: AsRef<str>>(&self, tag: S) -> bool {
        self.detection
            .get_include()
            .map(|d| d.tags.contains(tag.as_ref()))
            .or_else(|| {
                self.filter
                    .get_include()
                    .map(|f| f.tags.contains(tag.as_ref()))
            })
            .unwrap_or_default()
    }

    /// Returns `true` if the scan result includes the specified action.
    ///
    /// Checks both detection and filter rules for the given action.
    ///
    /// # Examples
    ///
    /// ```
    /// use gene::{Compiler, Engine};
    ///
    /// let mut compiler = Compiler::new();
    /// compiler.load_rules_from_str(r#"
    /// name: test.rule
    /// actions: ["alert", "log"]
    /// matches:
    ///     $a: .field == "value"
    /// condition: $a
    /// "#).unwrap();
    ///
    /// let mut engine = Engine::try_from(compiler).unwrap();
    /// // ... scan an event ...
    /// // let scan_result = engine.scan(&event).unwrap();
    /// // assert!(scan_result.includes_action("alert"));
    /// ```
    #[inline]
    pub fn includes_action<S: AsRef<str>>(&self, action: S) -> bool {
        self.detection
            .get_include()
            .map(|d| d.actions.contains(action.as_ref()))
            .or_else(|| {
                self.filter
                    .get_include()
                    .map(|f| f.actions.contains(action.as_ref()))
            })
            .unwrap_or_default()
    }

    /// Returns `true` if the scan result includes the specified MITRE ATT&CK ID.
    ///
    /// The comparison is case-insensitive. No validation is performed on the input
    /// ID - if it does not conform to MITRE ATT&CK ID format, this will return `false`.
    ///
    /// # Examples
    ///
    /// ```
    /// use gene::{Compiler, Engine};
    ///
    /// let mut compiler = Compiler::new();
    /// compiler.load_rules_from_str(r#"
    /// name: test.rule
    /// meta:
    ///     attack: ["T1059"]
    /// matches:
    ///     $a: .field == "value"
    /// condition: $a
    /// "#).unwrap();
    ///
    /// let mut engine = Engine::try_from(compiler).unwrap();
    /// // ... scan an event ...
    /// // let scan_result = engine.scan(&event).unwrap();
    /// // assert!(scan_result.includes_attack_id("t1059"));
    /// // assert!(scan_result.includes_attack_id("T1059"));
    /// ```
    #[inline]
    pub fn includes_attack_id<S: AsRef<str>>(&self, id: S) -> bool {
        let attack_id = id.as_ref().to_ascii_uppercase();

        self.detection
            .get_include()
            .map(|d| d.attack.contains(&Cow::from(&attack_id)))
            .unwrap_or_default()
    }
}

#[derive(Debug, Default, Clone)]
struct RuleCacheEntry {
    filters: Vec<usize>,
    detections: Vec<usize>,
}

/// Structure to represent an [`Event`] scanning engine.
/// Its role being to scan any structure implementing [`Event`] trait
/// with all the [`rules::Rule`] loaded into the engine
///
/// # Example
///
/// ```
/// use gene_derive::{Event, FieldGetter};
/// use gene::{Compiler, Engine, Event, FieldGetter, FieldValue, FieldNameIterator};
/// use std::borrow::Cow;
///
/// #[derive(FieldGetter)]
/// struct LogData {
///     a: String,
///     b: u64,
/// }
///
/// // we define our log event structure and derive Event
/// #[derive(Event, FieldGetter)]
/// #[event(id = self.event_id, source = "whatever".into())]
/// struct LogEvent<T> {
///    name: String,
///    some_field: u32,
///    event_id: i64,
///    data: LogData,
///    some_gen: T,
/// }
///
/// // We define a basic event
/// let event = LogEvent::<f64>{
///     name: "demo_event".into(),
///     some_field: 24,
///     event_id: 1,
///     data: LogData{
///         a: "some_inner_data".into(),
///         b: 42,
///     },
///     some_gen: 3.14,
/// };
///
/// let mut c = Compiler::new();
/// c.load_rules_from_str(r#"
/// ---
/// name: toast.it
/// match-on:
///     events:
///         whatever: [1]
/// meta:
///     tags: [ "my:super:tag" ]
///     attack: [ T1234 ]
///     authors: [ me ]
///     comments:
///         - just a show case
/// matches:
///     $n: .name == "demo_event"
///     $pi: .some_gen >= '3.14'
///     $a: .data.a ~= '(?i:some_INNER.*)'
///     $b: .data.b <= '42'
/// condition: $n and $pi and $a and $b
/// ..."#).unwrap();
/// let mut e = Engine::try_from(c).unwrap();
/// let scan_res = e.scan(&event).unwrap();
/// println!("{:#?}", scan_res);
///
/// assert!(scan_res.includes_detection("toast.it"));
/// assert!(scan_res.includes_tag("my:super:tag"));
/// assert!(scan_res.includes_attack_id("T1234"));
/// ```
#[derive(Debug, Default, Clone)]
pub struct Engine {
    // rule names mapping to rule index in rules member
    names: HashMap<String, usize>,
    // number of dependency states per scan, one per rule used as a dependency
    n_dep_states: usize,
    // all the rules in the engine
    rules: Vec<CompiledRule>,
    // cache the list of rules indexes to match a given (source, id)
    // key: (source, event_id)
    // value: vector of rule indexes
    rules_cache: HashMap<(Cow<'static, str>, i64), RuleCacheEntry>,
    // regex sets of fields with several regex operands, see build_sets
    field_sets: Vec<FieldSet>,
    // one lazy DFA cache per field set, kept across scans
    set_caches: Vec<Cache>,
    // false once rules changed since the sets were built
    sets_built: bool,
}

enum DepState {
    Match(bool),
    Error(rules::Error),
}

/// Evaluates rules on demand during a scan, memoizing dependency results so
/// that a dependency is evaluated at most once per event, however many rules
/// use it.
pub(crate) struct ScanContext<'a, E> {
    rules: &'a [CompiledRule],
    event: &'a E,
    n_dep_states: usize,
    // indexed by CompiledRule::dep_state_idx, allocated on the first dependency lookup
    dep_states: Vec<Option<DepState>>,
    // regex sets of the engine, and their outcome for this event, indexed
    // like sets and allocated on the first set lookup
    sets: &'a [FieldSet],
    caches: &'a mut [Cache],
    set_states: Vec<Option<SetState>>,
}

/// Outcome of a field set for one event
enum SetState {
    /// the field is missing
    Missing,
    /// the search failed: its operands are evaluated one by one
    Unsupported,
    /// the type of the field value and one outcome per pattern
    Done(&'static str, Vec<SetOutcome>),
}

/// Matches `v` with `dfa` the way DirectMatch::match_value does with each
/// pattern: list elements in order, depth first, a pattern stopping at its
/// first matching element, `None` values matching nothing, and failing on
/// any other non-string element reached before a match. `None` if a search
/// fails.
fn set_outcomes(dfa: &DFA, cache: &mut Cache, v: &FieldValue<'_>) -> Option<Vec<SetOutcome>> {
    struct Walk<'d> {
        dfa: &'d DFA,
        cache: &'d mut Cache,
        out: Vec<Option<SetOutcome>>,
        undecided: usize,
    }

    impl Walk<'_> {
        fn decide(&mut self, i: usize, o: SetOutcome) {
            if self.out[i].is_none() {
                self.out[i] = Some(o);
                self.undecided -= 1;
            }
        }

        // false if the search failed
        fn walk(&mut self, v: &FieldValue<'_>) -> bool {
            // decided patterns keep their outcome: the rest changes nothing
            if self.undecided == 0 {
                return true;
            }
            match v {
                FieldValue::String(s) => {
                    let input = Input::new(s.as_ref()).anchored(Anchored::Yes);
                    let mut st = OverlappingState::start();
                    loop {
                        if self
                            .dfa
                            .try_search_overlapping_rev(self.cache, &input, &mut st)
                            .is_err()
                        {
                            return false;
                        }
                        let Some(m) = st.get_match() else { break };
                        self.decide(m.pattern().as_usize(), SetOutcome::Match(true));
                        if self.undecided == 0 {
                            break;
                        }
                    }
                    true
                }
                FieldValue::Vector(items) => items.iter().all(|item| self.walk(item)),
                // no value: matches nothing and decides nothing
                FieldValue::None => true,
                _ => {
                    for i in 0..self.out.len() {
                        self.decide(i, SetOutcome::NotString);
                    }
                    true
                }
            }
        }
    }

    let n = dfa.pattern_len();
    let mut w = Walk {
        dfa,
        cache,
        out: vec![None; n],
        undecided: n,
    };
    w.walk(v).then(|| {
        w.out
            .into_iter()
            .map(|o| o.unwrap_or(SetOutcome::Match(false)))
            .collect()
    })
}

impl<'a, E> ScanContext<'a, E>
where
    E: for<'e> Event<'e>,
{
    fn new(rules: &'a [CompiledRule], n_dep_states: usize, event: &'a E) -> Self {
        Self {
            rules,
            event,
            n_dep_states,
            dep_states: Vec::new(),
            sets: &[],
            caches: &mut [],
            set_states: Vec::new(),
        }
    }

    fn with_sets(mut self, sets: &'a [FieldSet], caches: &'a mut [Cache]) -> Self {
        debug_assert_eq!(sets.len(), caches.len());
        self.sets = sets;
        self.caches = caches;
        self
    }

    /// Result of operand `m`, pattern `slot.1` of set `slot.0`; the set is
    /// matched against the event on its first use in this scan.
    pub(crate) fn match_in_set(
        &mut self,
        slot: (usize, usize),
        m: &DirectMatch,
    ) -> Result<bool, crate::rules::matcher::Error> {
        let (si, pi) = slot;
        let (Some(fs), Some(cache)) = (self.sets.get(si), self.caches.get_mut(si)) else {
            debug_assert!(false, "unknown regex set {si}");
            return m.match_event(self.event);
        };
        if self.set_states.is_empty() {
            self.set_states.resize_with(self.sets.len(), || None);
        }
        let event = self.event;
        let state =
            self.set_states[si].get_or_insert_with(|| match event.get_from_path(&fs.path) {
                None => SetState::Missing,
                Some(v) => match set_outcomes(&fs.dfa, cache, &v) {
                    Some(o) => SetState::Done(v.type_str(), o),
                    None => SetState::Unsupported,
                },
            });
        match state {
            SetState::Missing => m.result_of_set_outcome(None),
            SetState::Unsupported => m.match_event(event),
            SetState::Done(got, o) => m.result_of_set_outcome(Some((o[pi], *got))),
        }
    }

    pub(crate) fn match_rule_at(&mut self, idx: usize) -> Result<bool, rules::Error> {
        let rules = self.rules;
        let r = &rules[idx];

        // not a dependency -> evaluate rule
        let Some(d) = r.dep_state_idx else {
            return r.match_event(self.event, Some(self));
        };

        if self.dep_states.is_empty() {
            self.dep_states.resize_with(self.n_dep_states, || None);
        }

        // check if rule was already evaluated
        match &self.dep_states[d] {
            Some(DepState::Match(ok)) => return Ok(*ok),
            Some(DepState::Error(e)) => return Err(e.clone()),
            None => {}
        }

        if !r.can_match_on(self.event.source(), self.event.id()) {
            self.dep_states[d] = Some(DepState::Match(false));
            return Ok(false);
        }

        let res = r.match_event(self.event, Some(self));
        self.dep_states[d] = Some(match &res {
            Ok(ok) => DepState::Match(*ok),
            Err(e) => DepState::Error(e.clone()),
        });
        res
    }
}

impl TryFrom<Compiler> for Engine {
    type Error = compiler::Error;
    fn try_from(mut c: Compiler) -> Result<Self, Self::Error> {
        let mut e = Self::default();
        // we must be sure rules have been compiled
        c.compile()?;
        for r in c.compiled {
            e.insert_compiled(r);
        }
        Ok(e)
    }
}

impl Engine {
    /// creates a new event scanning engine
    pub fn new() -> Self {
        Self {
            ..Default::default()
        }
    }

    #[inline]
    pub(crate) fn insert_compiled(&mut self, mut r: CompiledRule) {
        // resolves this rule's dependency names to engine indices
        for dep in r.rule_deps_mut() {
            let i = self.names.get(dep.rule_name()).copied();
            debug_assert!(i.is_some(), "unknown dependency {}", dep.rule_name());
            if let Some(i) = i {
                dep.set_rule_index(i);
            }
        }
        // dependencies are always inserted before their dependents
        for d in r.depends.iter() {
            if let Some(&i) = self.names.get(d) {
                if !self.rules[i].is_dep() {
                    self.rules[i].dep_state_idx = Some(self.n_dep_states);
                    self.n_dep_states += 1;
                }
            }
        }
        self.names.insert(r.name.clone(), self.rules.len());
        self.rules.push(r);

        // cache becomes outdated
        self.rules_cache.clear();
        self.sets_built = false;
    }

    /// Groups the end-anchored regex operands of all rules by field, and gives
    /// each field with at least MIN_SET_PATTERNS of them one reverse DFA. A
    /// field whose DFA fails to build (size limits, unsupported syntax) keeps
    /// one regex per operand, and so do all other operands.
    fn build_sets(&mut self) {
        let mut groups: Vec<(XPath, Vec<String>)> = vec![];
        let mut index: HashMap<XPath, usize> = HashMap::new();
        // (group, pattern) of each operand, in rule then operand order
        let mut slots: Vec<Option<(usize, usize)>> = vec![];
        for r in self.rules.iter_mut() {
            for m in r.condition.operands_mut().matches_mut() {
                let Match::Direct(d) = m else { continue };
                *d.set_slot_mut() = None;
                slots.push(
                    d.regex_source()
                        .filter(|(_, src)| is_end_anchored(src))
                        .map(|(path, src)| {
                            let g = *index.entry(path.clone()).or_insert_with(|| {
                                groups.push((path.clone(), vec![]));
                                groups.len() - 1
                            });
                            groups[g].1.push(src);
                            (g, groups[g].1.len() - 1)
                        }),
                );
            }
        }

        // group index -> set index
        let mut set_of = vec![None; groups.len()];
        self.field_sets.clear();
        for (g, (path, patterns)) in groups.into_iter().enumerate() {
            if patterns.len() < MIN_SET_PATTERNS {
                continue;
            }
            if let Some(dfa) = build_reverse_dfa(&patterns) {
                set_of[g] = Some(self.field_sets.len());
                self.field_sets.push(FieldSet { path, dfa });
            }
        }
        self.set_caches = self
            .field_sets
            .iter()
            .map(|f| f.dfa.create_cache())
            .collect();

        let mut slots = slots.into_iter();
        for r in self.rules.iter_mut() {
            for m in r.condition.operands_mut().matches_mut() {
                let Match::Direct(d) = m else { continue };
                if let Some(Some((g, p))) = slots.next() {
                    *d.set_slot_mut() = set_of[g].map(|s| (s, p));
                }
            }
        }
        self.sets_built = true;
    }

    /// Must only be called on a cache miss: always rebuilds and overwrites the entry.
    #[inline]
    fn cache_rules(&mut self, src: &str, id: i64) {
        let mut tmp_filters = BTreeMap::new();
        let mut tmp_detections = BTreeMap::new();

        for (i, r) in self
            .rules
            .iter()
            // !!! do not enumerate after a filter otherwise indexes will
            // not be the good ones
            .enumerate()
            // we take only filter and detection rules
            .filter(|(_, r)| r.is_filter() || r.is_detection())
            // we take only rules that can match on that kind of event
            .filter(|(_, r)| r.can_match_on(src, id))
        {
            if r.is_filter() {
                tmp_filters.insert(((r.decision, r.severity), Cow::from(&r.name)), i);
            } else if r.is_detection() {
                tmp_detections.insert(((r.decision, r.severity), Cow::from(&r.name)), i);
            }
        }

        let entry = RuleCacheEntry {
            filters: tmp_filters.values().rev().cloned().collect(),
            detections: tmp_detections.values().rev().cloned().collect(),
        };

        self.rules_cache
            .insert((Cow::Owned(src.to_owned()), id), entry);
    }

    #[inline]
    fn cached_rules<'a>(&'a self, src: &'a str, id: i64) -> Option<&'a RuleCacheEntry> {
        self.rules_cache.get(&(Cow::Borrowed(src), id))
    }

    /// Returns the `Vec` of [CompiledRule] currently loaded in the engine
    pub fn compiled_rules(&self) -> &[CompiledRule] {
        &self.rules
    }

    /// returns the number of rules loaded in the engine
    #[inline]
    pub fn rules_count(&self) -> usize {
        self.rules.len()
    }

    /// returns true if no rules are loaded in the engine
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Scan an [`Event`] with all the rules loaded in the [`Engine`]
    ///
    /// Dependencies (`rule(name)` matches) are evaluated lazily, only when a
    /// condition reaches them, and at most once per event. Consequently, an
    /// error in a dependency the condition never reaches is not reported.
    ///
    /// When several rules fail, only the first error is returned, as later
    /// ones may only report a failed dependency rather than the root cause.
    pub fn scan<E>(
        &mut self,
        event: &E,
    ) -> Result<ScanResult<'_>, Box<(ScanResult<'_>, rules::Error)>>
    where
        E: for<'e> Event<'e>,
    {
        if !self.sets_built {
            self.build_sets();
        }

        // moved out for the scan, as cached_rules borrows self; restored
        // below, and rebuilt if a panic lost them
        let mut caches = std::mem::take(&mut self.set_caches);
        if caches.len() != self.field_sets.len() {
            caches = self
                .field_sets
                .iter()
                .map(|f| f.dfa.create_cache())
                .collect();
        }

        let mut sr = ScanResult::default_exclude();

        let src = event.source();
        let id = event.id();

        // a cache hit costs a single lookup, the cache is filled on miss only
        let cached_rules = match self.cached_rules(&src, id) {
            Some(cached) => cached,
            None => {
                self.cache_rules(&src, id);
                self.cached_rules(&src, id)
                    .expect("cache_rules always inserts an entry for (source, id)")
            }
        };

        let mut ctx = ScanContext::new(&self.rules, self.n_dep_states, event)
            .with_sets(&self.field_sets, &mut caches);

        let mut first_err = None;

        // we iterate over each because we don't want exclude rules from filter
        // exclude to impact detection include and vice versa
        for it in [cached_rules.filters.iter(), cached_rules.detections.iter()] {
            for &i in it {
                let r = &self.rules[i];
                // NB: a rule may also be a dependency, so it goes through the
                // memoizing scan context; can_match_on was already checked by cache_rules
                // and errors are recorded in first_err
                let ok = ctx.match_rule_at(i).unwrap_or_else(|e| {
                    first_err.get_or_insert(e);
                    false
                });

                // we process scan result
                if ok {
                    if r.decision.is_include() {
                        sr.update_include(r);
                    } else {
                        sr.update_exclude(r);
                        break;
                    }
                }
            }
        }

        drop(ctx);
        self.set_caches = caches;

        if let Some(err) = first_err {
            return Err((sr, err).into());
        }

        Ok(sr)
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{FieldGetter, FieldNameIterator};

    macro_rules! fake_event {
        ($name:tt, id=$id:literal, source=$source:literal, $(($path:literal, $value:expr)),*) => {
            struct $name {}

            impl<'f> FieldGetter<'f> for $name{

                fn get_from_iter(&'f self, _: FieldNameIterator<'_>) -> Option<$crate::FieldValue<'f>>{
                    unimplemented!()
                }

                fn get_from_path(&self, path: &crate::XPath) -> Option<$crate::FieldValue<'_>> {
                    match path.to_string_lossy().as_ref() {
                        $($path => Some($value.into()),)*
                        _ => None,
                    }
                }
            }

            impl<'e> Event<'e> for $name {

                fn id(&self) -> i64{
                    $id
                }

                fn source(&self) -> std::borrow::Cow<'_,str> {
                    $source.into()
                }
            }
        };
    }

    #[test]
    fn test_basic_match_scan() {
        let mut c = Compiler::new();

        c.load_rules_from_str(
            r#"
name: test
matches:
    $a: .ip ~= "^8\.8\."
condition: $a
actions: ["do_something"]
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("test"));
        assert!(sr.includes_action("do_something"));
        assert!(!sr.filter_decision().is_include());
        assert!(!sr.is_default_exclude());
        assert!(!sr.is_only_filter_include());
    }

    #[test]
    fn test_basic_match_scan_vector() {
        let mut c = Compiler::new();

        c.load_rules_from_str(
            r#"
name: test
matches:
    $a: .ip ~= "^8\.8\."
condition: $a
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(
            Dummy,
            id = 1,
            source = "test",
            (".ip", vec!["9.9.9.9", "8.8.4.4"])
        );
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.detection_decision().is_include());
        assert!(sr.includes_detection("test"));
    }

    #[test]
    fn test_basic_filter_scan() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: test
type: filter
matches:
    $a: .ip ~= "^8\.8\."
condition: $a
actions: ["do_something"]"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        let sr = e.scan(&Dummy {}).unwrap();
        // filter matches should not be put in matches
        assert!(!sr.includes_detection("test"));
        // actions should be propagated even if it is a filter
        assert!(sr.includes_action("do_something"));
        assert!(!sr.is_default_exclude());
        assert!(sr.filter_decision().is_include());
        assert!(sr.is_only_filter_include());
    }

    #[test]
    fn test_include_all_empty_filter() {
        // test that we must take all events when nothing is
        // included / excluded
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: test
type: filter
match-on:
    events:
        test: []
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(IpEvt, id = 1, source = "test", (".ip", "8.8.4.4"));
        e.scan(&IpEvt {}).unwrap();

        fake_event!(PathEvt, id = 2, source = "test", (".path", "/bin/ls"));
        e.scan(&PathEvt {}).unwrap();
    }

    #[test]
    fn test_include_filter() {
        // test that only events included must be included
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: test
type: filter
match-on:
    events:
        test: [ 2 ]
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(IpEvt, id = 1, source = "test", (".ip", "8.8.4.4"));
        // not explicitly included so it should not be
        assert!(e.scan(&IpEvt {}).unwrap().is_default_exclude());

        fake_event!(PathEvt, id = 2, source = "test", (".path", "/bin/ls"));
        assert!(e.scan(&PathEvt {}).unwrap().is_only_filter_include());
    }

    #[test]
    fn test_exclude_filter() {
        // test that only stuff excluded must be excluded
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: test
type: filter
match-on:
    events:
        test: [ -1 ]
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(IpEvt, id = 1, source = "test", (".ip", "8.8.4.4"));
        assert!(e.scan(&IpEvt {}).unwrap().is_default_exclude());

        // if not explicitely excluded it is included
        fake_event!(PathEvt, id = 2, source = "test", (".path", "/bin/ls"));
        assert!(e.scan(&PathEvt {}).unwrap().filter_decision().is_include());

        fake_event!(DnsEvt, id = 3, source = "test", (".domain", "test.com"));
        assert!(e.scan(&DnsEvt {}).unwrap().filter_decision().is_include());
    }

    #[test]
    fn test_mix_include_exclude_filter() {
        // test that when include and exclude filters are
        // specified we take only events in those
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: test
type: filter
match-on:
    events:
        test: [ -1, 2 ]
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(IpEvt, id = 1, source = "test", (".ip", "8.8.4.4"));
        assert!(e.scan(&IpEvt {}).unwrap().is_default_exclude());

        fake_event!(PathEvt, id = 2, source = "test", (".path", "/bin/ls"));
        assert!(e.scan(&PathEvt {}).unwrap().filter_decision().is_include());

        // this has not been excluded but not included so it should
        // not match
        fake_event!(DnsEvt, id = 3, source = "test", (".domain", "test.com"));
        assert!(e.scan(&DnsEvt {}).unwrap().is_default_exclude());
    }

    #[test]
    fn test_match_and_filter() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: match
matches:
    $a: .ip ~= "^8\.8\."
condition: $a
actions: ["do_something"]

---

name: filter
type: filter
match-on:
    events:
        test: [1]
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("match"));
        assert!(sr.includes_action("do_something"));
        assert!(sr.filter_decision().is_include());
        assert!(!sr.is_only_filter_include());
    }

    #[test]
    fn test_match_with_tags() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: test.1
meta:
    tags: ['some:random:tag']
match-on:
    events:
        test: []

---

name: test.2
meta:
    tags: ['another:tag', 'some:random:tag']
match-on:
    events:
        test: []

"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("test.1"));
        assert!(sr.includes_detection("test.2"));
        assert!(sr.includes_tag("some:random:tag"));
        assert!(sr.includes_tag("another:tag"));
    }

    #[test]
    fn test_match_with_attack() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: detect.t4343
meta:
    attack:
        - t4343
match-on:
    events:
        test: []

---

name: detect.t4242
meta:
    attack:
        - t4242
match-on:
    events:
        test: []
"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("detect.t4242"));
        assert!(sr.includes_detection("detect.t4343"));
        assert!(sr.includes_attack_id("t4242"));
        assert!(sr.includes_attack_id("t4343"));
    }

    #[test]
    fn test_rule_dependency() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: dep.rule
type: dependency
matches:
    $ip: .ip == '8.8.4.4'
condition: any of them

---

name: main
matches:
    $dep1: rule(dep.rule)
condition: all of them

---

name: match.all

"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("main"));
        assert!(!sr.includes_detection("dep.rule"));
        assert!(sr.includes_detection("match.all"));

        fake_event!(Dummy2, id = 1, source = "test", (".ip", "8.8.8.8"));
        let sr = e.scan(&Dummy2 {}).unwrap();
        assert!(!sr.includes_detection("main"));
        assert!(!sr.includes_detection("dep.rule"));
        assert!(sr.includes_detection("match.all"));
    }

    /// Event recording every field access
    struct Recorder {
        fields: HashMap<&'static str, &'static str>,
        accesses: std::cell::RefCell<Vec<String>>,
    }

    impl Recorder {
        fn new(fields: &[(&'static str, &'static str)]) -> Self {
            Self {
                fields: fields.iter().copied().collect(),
                accesses: Default::default(),
            }
        }

        fn count(&self, path: &str) -> usize {
            self.accesses.borrow().iter().filter(|p| *p == path).count()
        }
    }

    impl<'f> FieldGetter<'f> for Recorder {
        fn get_from_iter(&'f self, _: FieldNameIterator<'_>) -> Option<FieldValue<'f>> {
            unimplemented!()
        }

        fn get_from_path(&self, path: &crate::XPath) -> Option<FieldValue<'_>> {
            let path = path.to_string_lossy().to_string();
            let v = self.fields.get(path.as_str()).map(|&v| v.into());
            self.accesses.borrow_mut().push(path);
            v
        }
    }

    impl<'e> Event<'e> for Recorder {
        fn id(&self) -> i64 {
            1
        }

        fn source(&self) -> std::borrow::Cow<'_, str> {
            "test".into()
        }
    }

    fn engine(rules: &str) -> Engine {
        let mut c = Compiler::new();
        c.load_rules_from_str(rules).unwrap();
        Engine::try_from(c).unwrap()
    }

    const DEP_TARGET: &str = r#"
name: dep.target
type: dependency
matches:
    $t: .target ~= '^/etc/'
condition: $t
"#;

    #[test]
    fn test_lazy_dep_not_reached() {
        let mut e = engine(&format!(
            r#"{DEP_TARGET}
---
name: susp.filemod.cli
matches:
    $cmd: .cmd ~= '(chmod|chattr)'
    $dep: rule(dep.target)
condition: $cmd && $dep
"#
        ));

        let ev = Recorder::new(&[(".cmd", "ls"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(!sr.includes_detection("susp.filemod.cli"));
        assert_eq!(*ev.accesses.borrow(), vec![".cmd".to_string()]);

        let ev = Recorder::new(&[(".cmd", "chmod"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(sr.includes_detection("susp.filemod.cli"));
        assert_eq!(*ev.accesses.borrow(), vec![".cmd", ".target"]);
    }

    #[test]
    fn test_lazy_dep_other_event() {
        let mut e = engine(
            r#"
name: dep.target
type: dependency
match-on:
    events:
        test: [ 2 ]
matches:
    $t: .target ~= '^/etc/'
condition: $t
---
name: susp.filemod.cli
matches:
    $cmd: .cmd ~= '(chmod|chattr)'
    $dep: rule(dep.target)
condition: $cmd && $dep
"#,
        );

        let ev = Recorder::new(&[(".cmd", "chmod"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(!sr.includes_detection("susp.filemod.cli"));
        assert_eq!(*ev.accesses.borrow(), vec![".cmd".to_string()]);
    }

    #[test]
    fn test_lazy_dep_shared() {
        let mut e = engine(&format!(
            r#"{DEP_TARGET}
---
name: first
matches:
    $dep: rule(dep.target)
condition: $dep
---
name: second
matches:
    $dep: rule(dep.target)
    $first: rule(first)
condition: $dep and $first
"#
        ));

        let ev = Recorder::new(&[(".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(sr.includes_detection("first"));
        assert!(sr.includes_detection("second"));
        assert_eq!(ev.count(".target"), 1);
    }

    #[test]
    fn test_detection_as_dep() {
        let mut e = engine(
            r#"
name: chmod
matches:
    $cmd: .cmd ~= 'chmod'
condition: $cmd
---
name: a.chmod.etc
matches:
    $chmod: rule(chmod)
    $t: .target ~= '^/etc/'
condition: $chmod and $t
---
name: z.chmod.tmp
matches:
    $chmod: rule(chmod)
    $t: .target ~= '^/tmp/'
condition: $chmod or $t
"#,
        );

        let ev = Recorder::new(&[(".cmd", "chmod"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(sr.includes_detection("chmod"));
        assert!(sr.includes_detection("a.chmod.etc"));
        assert!(sr.includes_detection("z.chmod.tmp"));
        assert_eq!(ev.count(".cmd"), 1);
        assert!(e.rules[e.names["chmod"]].is_dep());
        assert!(!e.rules[e.names["a.chmod.etc"]].is_dep());
    }

    #[test]
    fn test_lazy_dep_nested() {
        let mut e = engine(&format!(
            r#"{DEP_TARGET}
---
name: dep.mid
type: dependency
matches:
    $d: rule(dep.target)
    $u: .user == 'root'
condition: $u and $d
---
name: top
matches:
    $d: rule(dep.mid)
condition: $d
"#
        ));

        let ev = Recorder::new(&[(".user", "root"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(sr.includes_detection("top"));
        assert_eq!(*ev.accesses.borrow(), vec![".user", ".target"]);

        let ev = Recorder::new(&[(".user", "bob"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(!sr.includes_detection("top"));
        assert_eq!(*ev.accesses.borrow(), vec![".user"]);
    }

    #[test]
    fn test_lazy_dep_error() {
        let mut e = engine(
            r#"
name: dep.err
type: dependency
matches:
    $m: .missing == 'x'
condition: $m
---
name: rule
matches:
    $cmd: .cmd == 'chmod'
    $dep: rule(dep.err)
condition: $cmd && !$dep
"#,
        );

        // the errored dependency is never reached so no error is reported
        let ev = Recorder::new(&[(".cmd", "ls")]);
        assert!(e.scan(&ev).is_ok());

        // the error is reported and a negated failed dependency does not match
        let ev = Recorder::new(&[(".cmd", "chmod")]);
        let err = e.scan(&ev).unwrap_err();
        assert!(!err.0.includes_detection("rule"));
        assert!(err.1.to_string().contains(".missing"), "{}", err.1);
        assert_eq!(ev.count(".missing"), 1);
    }

    #[test]
    fn test_unknown_dependency() {
        let missing = r#"
name: rule
matches:
    $dep: rule(missing)
condition: $dep
"#;
        // insert_compiled expects dependencies to be inserted first
        let after = format!("{missing}---\nname: missing\ncondition: true\n");

        for rules in [missing, &after] {
            let mut c = Compiler::new();
            c.load_rules_from_str(rules).unwrap();
            assert!(matches!(
                Engine::try_from(c),
                Err(compiler::Error::UnknownRuleDependency { rule, dep })
                    if rule == "rule" && dep == "missing"
            ));
        }
    }

    #[test]
    fn test_of_cheap_operands_first() {
        // $a sorts first by name, so this only passes if the cheaper $b is evaluated first
        let mut e = engine(
            r#"
name: rule
matches:
    $a: .missing ~= 'x'
    $b: .present == 'x'
condition: any of them
"#,
        );

        let ev = Recorder::new(&[(".present", "x")]);
        let sr = e.scan(&ev).unwrap();
        assert!(sr.includes_detection("rule"));
        assert_eq!(ev.count(".missing"), 0);
    }

    #[test]
    fn test_lazy_dep_cached_error() {
        let e = engine(
            r#"
name: dep.err
type: dependency
matches:
    $m: .missing == 'x'
condition: $m
---
name: rule
matches:
    $dep: rule(dep.err)
condition: $dep
"#,
        );

        let ev = Recorder::new(&[]);
        let mut ctx = ScanContext::new(&e.rules, e.n_dep_states, &ev);
        let dep = e.names["dep.err"];

        let first = ctx.match_rule_at(dep).unwrap_err();
        assert!(first.to_string().contains(".missing"), "{first}");

        // the cached error is the original one
        assert_eq!(ctx.match_rule_at(dep).unwrap_err(), first);
        assert_eq!(ev.count(".missing"), 1);
    }

    #[test]
    fn test_lazy_dep_exclude() {
        let mut e = engine(&format!(
            r#"{DEP_TARGET}
---
name: excl
decision: exclude
matches:
    $dep: rule(dep.target)
condition: $dep
---
name: incl
matches:
    $dep: rule(dep.target)
    $u: .user == 'root'
condition: $dep and $u
"#
        ));

        let ev = Recorder::new(&[(".user", "root"), (".target", "/etc/passwd")]);
        let sr = e.scan(&ev).unwrap();
        assert!(!sr.detection_decision().is_include());
        assert!(!sr.includes_detection("incl"));
        assert_eq!(*ev.accesses.borrow(), vec![".target"]);
    }

    #[test]
    fn test_deep_diamond_deps() {
        // ladder of diamonds: without memoization, scanning would revisit
        // shared sub-graphs exponentially in depth
        const DEPTH: usize = 31;

        let mut rules = String::from(
            "name: l0\ntype: dependency\nmatches:\n  $ip: .ip == '8.8.4.4'\ncondition: $ip\n",
        );
        for k in 1..=DEPTH {
            for side in ["a", "b"] {
                rules.push_str(&format!(
                    "---\nname: {side}{k}\ntype: dependency\nmatches:\n  $r: rule(l{})\ncondition: $r\n",
                    k - 1
                ));
            }
            rules.push_str(&format!(
                "---\nname: l{k}\ntype: dependency\nmatches:\n  $x: rule(a{k})\n  $y: rule(b{k})\ncondition: $x and $y\n"
            ));
        }
        rules.push_str(&format!(
            "---\nname: top\nmatches:\n  $l: rule(l{DEPTH})\ncondition: $l\n"
        ));

        let mut c = Compiler::new();
        c.load_rules_from_str(rules).unwrap();
        let mut e = Engine::try_from(c).unwrap();

        fake_event!(Dummy, id = 1, source = "test", (".ip", "8.8.4.4"));
        assert!(e.scan(&Dummy {}).unwrap().includes_detection("top"));

        fake_event!(Dummy2, id = 1, source = "test", (".ip", "8.8.8.8"));
        assert!(!e.scan(&Dummy2 {}).unwrap().includes_detection("top"));
    }

    #[test]
    fn test_compiled_rules() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: dep.rule
type: dependency

---

name: main
type: filter

---

name: multi.deps
type: detection
"#,
        )
        .unwrap();

        let e = Engine::try_from(c).unwrap();

        assert_eq!(
            e.compiled_rules().iter().filter(|c| c.is_filter()).count(),
            1
        );
        assert_eq!(
            e.compiled_rules()
                .iter()
                .filter(|c| c.is_detection())
                .count(),
            1
        );
    }

    #[test]
    fn test_rule_dependency_bug() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: dep.rule
type: dependency
match-on:
    events:
        test: [ 1 ]
matches:
    $ip: .ipv6 == '::1'
condition: any of them

---

name: main
matches:
    $dep1: rule(dep.rule)
condition: all of them

---

name: match.all

"#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(Dummy, id = 1, source = "test", (".ipv6", "::1"));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("main"));
        assert!(!sr.includes_detection("dep.rule"));
        assert!(sr.includes_detection("match.all"));

        fake_event!(Dummy2, id = 2, source = "test", (".ip", "8.8.8.8"));
        let sr = e.scan(&Dummy2 {}).unwrap();
        assert!(!sr.includes_detection("main"));
        assert!(!sr.includes_detection("dep.rule"));
        assert!(sr.includes_detection("match.all"));
    }

    #[test]
    fn test_decision_include_behavior() {
        // Test basic include decision behavior
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
    name: include.rule
    matches:
        $a: .ip == "8.8.4.4"
    condition: $a
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(TestEvent, id = 1, source = "test", (".ip", "8.8.4.4"));

        let sr = e.scan(&TestEvent {}).unwrap();
        assert!(sr.includes_detection("include.rule"));
        assert!(sr.detection_decision().is_include());
    }

    #[test]
    fn test_decision_exclude_behavior() {
        // Test basic exclude decision behavior
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
    name: exclude.rule
    decision: exclude
    matches:
        $a: .ip == "8.8.4.4"
    condition: $a
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();
        fake_event!(TestEvent, id = 1, source = "test", (".ip", "8.8.4.4"));

        let sr = e.scan(&TestEvent {}).unwrap();
        assert!(!sr.is_default_exclude());
        assert!(sr.detection_decision().is_exclude());
    }

    #[test]
    fn test_decision_exclude_stops_processing() {
        // Test that exclude decisions stop further rule processing
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: first.rule
matches:
    $a: .field == "value"
condition: $a

---
name: exclude.rule
decision: exclude
matches:
    $b: .other == "trigger"
condition: $b

---
name: third.rule
matches:
    $c: .another == "should_not_match"
condition: $c
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(
            TestEvent,
            id = 1,
            source = "test",
            (".field", "value"),
            (".other", "trigger"),
            (".another", "should_not_match")
        );

        let sr = e.scan(&TestEvent {}).unwrap();
        assert!(!sr.includes_detection("first.rule"));
        assert!(!sr.includes_detection("exclude.rule"));
        assert!(!sr.includes_detection("third.rule"));
        assert!(sr.detection_decision().is_exclude())
    }

    #[test]
    fn test_decision_include_continues_processing() {
        // Test that include decisions allow all rules to process
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: first.rule
matches:
    $a: .field == "value"
condition: $a

---
name: second.rule
matches:
    $b: .other == "trigger"
condition: $b

---
name: third.rule
matches:
    $c: .another == "match"
condition: $c
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(
            TestEvent,
            id = 1,
            source = "test",
            (".field", "value"),
            (".other", "trigger"),
            (".another", "match")
        );

        let sr = e.scan(&TestEvent {}).unwrap();
        assert!(sr.includes_detection("first.rule"));
        assert!(sr.includes_detection("second.rule"));
        assert!(sr.includes_detection("third.rule"));
        assert!(sr.detection_decision().is_include())
    }

    #[test]
    fn test_decision_mixed_scenarios_1() {
        // Test mixed include/exclude scenarios
        // Both detection and filter should be included
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: filter.rule
type: filter
matches:
    $a: .field == "value"
condition: $a

---
name: detection.rule
matches:
    $b: .other == "trigger"
condition: $b
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(
            TestEvent,
            id = 1,
            source = "test",
            (".field", "value"),
            (".other", "trigger")
        );

        let sr = e.scan(&TestEvent {}).unwrap();
        assert!(sr.includes_filter("filter.rule"));
        assert!(sr.includes_detection("detection.rule"));
        assert!(sr.filter_decision().is_include());
        assert!(sr.detection_decision().is_include());
    }

    #[test]
    fn test_decision_mixed_scenarios_2() {
        // Test mixed include/exclude scenarios where
        // we exclude event in a filter but a detection
        // might include it too.
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: filter.rule
type: filter
decision: exclude
matches:
    $a: .field == "value"
condition: $a

---
name: detection.rule
matches:
    $b: .other == "trigger"
condition: $b
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(
            TestEvent,
            id = 1,
            source = "test",
            (".field", "value"),
            (".other", "trigger")
        );

        let sr = e.scan(&TestEvent {}).unwrap();
        // filter must exclude
        assert!(!sr.includes_filter("filter.rule"));
        assert!(sr.filter_decision().is_exclude());

        // detection must include
        assert!(sr.includes_detection("detection.rule"));
        assert!(sr.detection_decision().is_include());
    }

    #[test]
    fn test_decision_mixed_scenarios_3() {
        // Test mixed include/exclude scenarios where
        // we exclude event in adetection but a filter
        // includes it.
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
---
name: filter.rule
type: filter
matches:
    $a: .field == "value"
condition: $a

---
name: detection.rule
decision: exclude
matches:
    $b: .other == "trigger"
condition: $b
    "#,
        )
        .unwrap();

        let mut e = Engine::try_from(c).unwrap();

        fake_event!(
            TestEvent,
            id = 1,
            source = "test",
            (".field", "value"),
            (".other", "trigger")
        );

        let sr = e.scan(&TestEvent {}).unwrap();
        // filter must include
        assert!(sr.includes_filter("filter.rule"));
        assert!(sr.filter_decision().is_include());

        // detection must exclude
        assert!(!sr.includes_detection("detection.rule"));
        assert!(sr.detection_decision().is_exclude());
    }

    #[test]
    fn test_match_through_arc() {
        use gene_derive::{Event, FieldGetter};
        use std::sync::Arc;

        #[derive(FieldGetter)]
        struct Inner {
            field: String,
            num: u64,
        }

        #[derive(Event, FieldGetter)]
        #[event(id = 1, source = "test".into())]
        struct ArcEvent {
            data: Arc<Inner>,
        }

        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: test
matches:
    $a: .data.field == "value"
    $b: .data.num > 41
condition: $a and $b
"#,
        )
        .unwrap();
        let mut e = Engine::try_from(c).unwrap();

        let sr = e
            .scan(&ArcEvent {
                data: Arc::new(Inner {
                    field: "value".into(),
                    num: 42,
                }),
            })
            .unwrap();
        assert!(sr.includes_detection("test"));
    }

    #[test]
    fn test_none_field_no_match_no_error() {
        let mut e = engine(
            r#"
name: test
matches:
    $a: .f == 'x'
condition: $a
"#,
        );
        fake_event!(Dummy, id = 1, source = "test", (".f", FieldValue::None));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(!sr.includes_detection("test"));
    }

    #[test]
    fn test_none_field_does_not_abort_rule() {
        let mut e = engine(
            r#"
name: test
matches:
    $host: .host ~= 'evil'
    $ip: .ip == '8.8.4.4'
condition: $host or $ip
"#,
        );
        fake_event!(
            Dummy,
            id = 1,
            source = "test",
            (".host", FieldValue::None),
            (".ip", "8.8.4.4")
        );
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("test"));
    }

    #[test]
    fn test_negated_none_field_matches() {
        let mut e = engine(
            r#"
name: test
matches:
    $a: .f == 'x'
condition: not $a
"#,
        );
        fake_event!(Dummy, id = 1, source = "test", (".f", FieldValue::None));
        let sr = e.scan(&Dummy {}).unwrap();
        assert!(sr.includes_detection("test"));
    }

    #[test]
    fn test_missing_field_is_still_error() {
        let mut e = engine(
            r#"
name: test
matches:
    $a: .missing == 'x'
condition: $a
"#,
        );
        fake_event!(Dummy, id = 1, source = "test", (".f", FieldValue::None));
        let err = e.scan(&Dummy {}).unwrap_err();
        assert!(!err.0.includes_detection("test"));
        assert!(
            matches!(
                err.1.kind,
                rules::ErrorKind::Eval(rules::MatchError::FieldNotFound(_))
            ),
            "{}",
            err.1
        );
    }

    /// Event with one field `.p` of any value, or none at all
    struct ValueEvent(Option<FieldValue<'static>>);

    impl<'f> FieldGetter<'f> for ValueEvent {
        fn get_from_iter(&'f self, _: FieldNameIterator<'_>) -> Option<FieldValue<'f>> {
            unimplemented!()
        }

        fn get_from_path(&self, path: &crate::XPath) -> Option<FieldValue<'_>> {
            match path.to_string_lossy().as_ref() {
                ".p" => self.0.clone(),
                _ => None,
            }
        }
    }

    impl<'e> Event<'e> for ValueEvent {
        fn id(&self) -> i64 {
            1
        }

        fn source(&self) -> std::borrow::Cow<'_, str> {
            "test".into()
        }
    }

    // one rule per regex operand, so that detections show each operand's
    // result; many end-anchored patterns on one field, and two that are not
    const FIELD_REGEX_RULES: &str = r#"
name: sh
matches:
    $a: .p ~= '/(sh|bash)$'
condition: $a
---
name: curl
matches:
    $a: .p ~= '/curl$'
condition: $a
---
name: python
matches:
    $a: .p imatches '/PYTHON[0-9.]*$'
condition: $a
---
name: tmp
matches:
    $a: .p ~= '^/tmp/.*$'
condition: $a
---
name: init
matches:
    $a: .p ~= '(^|/)init$'
condition: $a
---
name: utf8
matches:
    $a: .p ~= '/très$'
condition: $a
---
name: word
matches:
    $a: .p ~= '\bbash$'
condition: $a
---
name: empty
matches:
    $a: .p ~= '^$'
condition: $a
---
name: opt
matches:
    $a: .p ~= '^/opt/'
condition: $a
---
name: alt
matches:
    $a: .p ~= '/sh$|/never'
condition: $a
"#;

    /// Sorted detections, and the kind of the first error if any
    fn detections_and_error(e: &mut Engine, ev: &ValueEvent) -> (Vec<String>, Option<String>) {
        let (sr, err) = match e.scan(ev) {
            Ok(sr) => (sr, None),
            Err(b) => {
                let (sr, err) = *b;
                (sr, Some(err))
            }
        };
        let mut d: Vec<String> = sr
            .detection
            .get_include()
            .map(|d| d.rules.iter().map(|r| r.to_string()).collect())
            .unwrap_or_default();
        d.sort();
        let err = err.map(|e| match e.kind {
            rules::ErrorKind::Eval(rules::MatchError::IncompatibleTypes { got, .. }) => {
                format!("IncompatibleTypes got {got}")
            }
            rules::ErrorKind::Eval(rules::MatchError::FieldNotFound(p)) => {
                format!("FieldNotFound {p}")
            }
            k => format!("{k:?}"),
        });
        (d, err)
    }

    #[test]
    fn test_regex_operands_on_one_field() {
        use FieldValue::{Number, Vector};
        let s = |x: &str| FieldValue::String(x.to_string().into());
        let long = format!("{}/bin/bash", "/x".repeat(40_000));
        let deep = (0..64).fold(s("/usr/bin/curl"), |v, _| Vector(vec![v]));
        let many: Vec<_> = (0..10_000)
            .map(|i| s(&format!("/usr/bin/tool{i}")))
            .chain([s("/sbin/init")])
            .collect();

        let incompatible = Some("IncompatibleTypes got vector");
        #[rustfmt::skip]
        let cases: Vec<(Option<FieldValue<'static>>, &[&str], Option<&str>)> = vec![
            (Some(s("/usr/bin/bash")), &["sh", "word"], None),
            (Some(s("/usr/bin/bashh")), &[], None),
            (Some(s("/usr/bin/Python3.12")), &["python"], None),
            (Some(s("/tmp/x/sh")), &["alt", "sh", "tmp"], None),
            (Some(s("/x/très")), &["utf8"], None),
            // \b on a non-ASCII haystack
            (Some(s("/très/bash")), &["sh", "word"], None),
            (Some(s("")), &["empty"], None),
            (Some(s("/never/x")), &["alt"], None),
            (Some(s("/opt/bin/curl")), &["curl", "opt"], None),
            (Some(s(&long)), &["sh", "word"], None),
            // list elements in order, each operand stops at its first match
            (Some(Vector(vec![s("/sbin/init"), s("/usr/bin/curl")])), &["curl", "init"], None),
            (Some(Vector(vec![])), &[], None),
            (Some(Vector(vec![s("/a"), Vector(vec![Vector(vec![s("/tmp/z")])])])), &["tmp"], None),
            (Some(deep), &["curl"], None),
            (Some(Vector(many)), &["init"], None),
            // a non-string element fails the operands that reach it undecided
            (Some(Vector(vec![s("/bin/sh"), Number(1.into())])), &["alt", "sh"], incompatible),
            (Some(Vector(vec![Number(1.into()), s("/bin/sh")])), &[], incompatible),
            (Some(Vector(vec![s("/opt/x"), Number(1.into()), s("/bin/sh")])), &["opt"], incompatible),
            // a None element or value is no value: it matches nothing
            (Some(Vector(vec![FieldValue::None, s("/usr/bin/python3")])), &["python"], None),
            (Some(FieldValue::None), &[], None),
            (Some(Number(1.into())), &[], Some("IncompatibleTypes got number")),
            (None, &[], Some("FieldNotFound .p")),
        ];

        let mut e = engine(FIELD_REGEX_RULES);
        for (v, want, want_err) in cases {
            let ev = ValueEvent(v);
            let (got, err) = detections_and_error(&mut e, &ev);
            assert_eq!(got, want, "detections on {:?}", ev.0);
            assert_eq!(err.as_deref(), want_err, "error on {:?}", ev.0);
        }
    }

    #[test]
    fn test_regex_operands_after_insert() {
        let mut e = engine(FIELD_REGEX_RULES);
        let ev = ValueEvent(Some("/usr/bin/zsh".into()));
        assert_eq!(detections_and_error(&mut e, &ev), (vec![], None));

        let mut c = Compiler::new();
        c.load_rules_from_str("name: zsh\nmatches:\n    $a: .p ~= '/zsh$'\ncondition: $a\n")
            .unwrap();
        c.compile().unwrap();
        for r in c.compiled {
            e.insert_compiled(r);
        }
        assert_eq!(
            detections_and_error(&mut e, &ev),
            (vec!["zsh".to_string()], None)
        );
    }

    /// Event of arbitrary field values, for the regex set tests
    struct AnyEvent {
        fields: HashMap<&'static str, FieldValue<'static>>,
    }

    impl<'f> FieldGetter<'f> for AnyEvent {
        fn get_from_iter(&'f self, _: FieldNameIterator<'_>) -> Option<FieldValue<'f>> {
            unimplemented!()
        }

        fn get_from_path(&self, path: &crate::XPath) -> Option<FieldValue<'_>> {
            self.fields.get(path.to_string_lossy().as_ref()).cloned()
        }
    }

    impl<'e> Event<'e> for AnyEvent {
        fn id(&self) -> i64 {
            1
        }

        fn source(&self) -> std::borrow::Cow<'_, str> {
            "test".into()
        }
    }

    /// Small deterministic generator, so that failures reproduce
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    // operands of SET_RULES: .exe, .ancestors and .nowhere have at least
    // MIN_SET_PATTERNS end-anchored regexes and get a set, .cmd does not
    const SET_RULES: &str = r#"
name: shell.dep
type: dependency
matches:
    $exe: .exe ~= '/[^/]*/(sh|bash|dash)(-[a-zA-Z0-9._]+)?$'
    $anc: .ancestors ~= '/[^/]*/(sh|bash|dash)(-[a-zA-Z0-9._]+)?$'
    $exe_b: .exe ~= '\bbash$'
    $anc_b: .ancestors ~= '\bbash$'
    $exe_w: .exe ~= '(?u)\w+sh$'
condition: any of them
---
name: tools.dep
type: dependency
matches:
    $exe: .exe ~= '/(curl|wget)$'
    $exe_i: .exe imatches '/PYTHON[0-9.]*$'
    $exe_t: .exe ~= '^/tmp/.*$'
    $exe_m: .exe ~= '^memfd:.*$'
    $exe_x: .exe ~= '(?:/x$)|(?:^/y/.*$)'
    $exe_u: .exe ~= '/très$'
    $exe_n: .exe ~= '/bin/bash\n$'
    $anc1: .ancestors ~= '/[^/]*/(curl|wget)$'
    $anc2: .ancestors imatches '/PYTHON[0-9.]*$'
    $anc3: .ancestors ~= '^/tmp/.*$'
    $anc4: .ancestors ~= '\|memfd:[a-z]$'
    $anc5: .ancestors ~= '(^|/)init$'
    $anc6: .ancestors ~= '/très$'
    $anc7: .ancestors ~= '/bin/sh$|/never'
    $anc8: .ancestors ~= '^/tmp/'
    $anc9: .ancestors ~= '^$'
    $m1: .nowhere ~= 'a$'
    $m2: .nowhere ~= 'b$'
    $m3: .nowhere ~= 'c$'
    $m4: .nowhere ~= 'd$'
    $m5: .nowhere ~= 'e$'
    $m6: .nowhere ~= 'f$'
    $m7: .nowhere ~= 'g$'
    $m8: .nowhere ~= 'h$'
condition: any of them
---
name: shell
matches:
    $d: rule(shell.dep)
condition: $d
---
name: tools
matches:
    $d: rule(tools.dep)
    $cmd: .cmd ~= '(?i)base64\s+-d$'
    $cmd2: .cmd ~= '\bnc\b.*-e'
condition: any of them
---
name: all.anc
matches:
    $a: .ancestors ~= '.$'
    $b: .ancestors ~= 'never-there$'
condition: $a and not $b
"#;

    const PIECES: &[&str] = &[
        "/usr/bin/bash",
        "/bin/sh",
        "/usr/bin/dash-5.1",
        "/usr/bin/bashh",
        "/usr/bin/curl",
        "/usr/bin/wget",
        "/usr/bin/python3.12",
        "/usr/bin/Python3",
        "/tmp/x",
        "/x/tmp/y",
        "memfd:a",
        "|memfd:a",
        "/sbin/init",
        "?",
        "(truncated)",
        "",
        "/",
        "//bash",
        "/usr/bin/bash-",
        "/usr/bin/sh-x.y_z",
        "/très/bash",
        "/a/b/c/d/e/f/g/bash\n",
        "base64 -d",
        "BASE64   -d x",
        "nc 1.2.3.4 -e /bin/sh",
        "ncat -e",
        "/never/x",
        "/tmp/a/never-there",
        "/x",
        "/y/z",
    ];

    fn random_value(rng: &mut XorShift, depth: usize) -> FieldValue<'static> {
        match rng.below(if depth > 2 { 6 } else { 9 }) {
            0..=3 => FieldValue::String(PIECES[rng.below(PIECES.len())].to_string().into()),
            4 => {
                // a long path of random segments
                let n = 1 + rng.below(64);
                let p: String = (0..n)
                    .map(|_| format!("/{}", PIECES[rng.below(PIECES.len())].trim_matches('/')))
                    .collect();
                FieldValue::String(p.into())
            }
            5 => FieldValue::Number((rng.below(100) as i64).into()),
            6 => FieldValue::None,
            _ => FieldValue::Vector(
                (0..rng.below(12))
                    .map(|_| random_value(rng, depth + 1))
                    .collect(),
            ),
        }
    }

    fn random_event(rng: &mut XorShift) -> AnyEvent {
        let mut fields = HashMap::new();
        for f in [".exe", ".ancestors", ".cmd"] {
            // some fields missing
            if rng.below(8) != 0 {
                fields.insert(f, random_value(rng, 0));
            }
        }
        AnyEvent { fields }
    }

    /// Every operand answered from a set gives the result, error included,
    /// that evaluating it alone gives.
    fn assert_operands_equivalent(e: &mut Engine, ev: &AnyEvent) -> usize {
        if !e.sets_built {
            e.build_sets();
        }
        let mut ctx = ScanContext::new(&e.rules, e.n_dep_states, ev)
            .with_sets(&e.field_sets, &mut e.set_caches);
        let mut checked = 0;
        for r in e.rules.iter() {
            for m in r.condition.operands().matches() {
                let Match::Direct(d) = m else { continue };
                let Some(slot) = d.set_slot else { continue };
                assert_eq!(
                    ctx.match_in_set(slot, d),
                    d.match_event(ev),
                    "rule={} operand={d:?} event={:?}",
                    r.name,
                    ev.fields
                );
                checked += 1;
            }
        }
        checked
    }

    /// Scan outcome with hash sets sorted, since their order is not stable
    fn comparable(r: Result<ScanResult<'_>, Box<(ScanResult<'_>, rules::Error)>>) -> String {
        fn sorted(s: &HashSet<Cow<'_, str>>) -> Vec<String> {
            let mut v: Vec<_> = s.iter().map(|x| x.to_string()).collect();
            v.sort();
            v
        }
        fn res(r: &ScanResult<'_>) -> String {
            let f = match &r.filter {
                ScanDecision::Include(f) => {
                    format!(
                        "inc {:?} {:?} {:?}",
                        sorted(&f.rules),
                        sorted(&f.tags),
                        sorted(&f.actions)
                    )
                }
                ScanDecision::Exclude(x) => format!("exc {x:?}"),
            };
            let d = match &r.detection {
                ScanDecision::Include(d) => format!(
                    "inc {:?} {:?} {:?} {:?} {}",
                    sorted(&d.rules),
                    sorted(&d.tags),
                    sorted(&d.attack),
                    sorted(&d.actions),
                    d.severity
                ),
                ScanDecision::Exclude(x) => format!("exc {x:?}"),
            };
            format!("{f} | {d}")
        }
        match r {
            Ok(r) => format!("ok {}", res(&r)),
            Err(b) => format!("err {} {:?}", res(&b.0), b.1),
        }
    }

    fn set_engine() -> Engine {
        let mut c = Compiler::new();
        c.load_rules_from_str(SET_RULES).unwrap();
        Engine::try_from(c).unwrap()
    }

    #[test]
    fn test_field_sets_built() {
        assert!(is_end_anchored("/(a|b)$"));
        assert!(is_end_anchored("(?i)x$|y$"));
        assert!(is_end_anchored("^$"));
        assert!(!is_end_anchored("/bin/sh$|/never"));
        assert!(!is_end_anchored("^/tmp/"));
        assert!(!is_end_anchored("a(?m:$)"));
        assert!(!is_end_anchored("a\\z|"));

        let mut e = set_engine();
        e.build_sets();
        let mut paths: Vec<_> = e
            .field_sets
            .iter()
            .map(|f| (f.path.to_string_lossy().to_string(), f.dfa.pattern_len()))
            .collect();
        paths.sort();
        // .ancestors: 2 + 7 of tools.dep (not $anc7, $anc8) + 2 of all.anc;
        // .exe: 3 + 7; .cmd has 1 end-anchored operand only
        assert_eq!(
            paths,
            vec![
                (".ancestors".into(), 11),
                (".exe".into(), 10),
                (".nowhere".into(), 8)
            ]
        );
        assert_eq!(e.set_caches.len(), 3);
    }

    #[test]
    fn test_field_sets_equivalent_operands() {
        let mut e = set_engine();
        let mut rng = XorShift(0x9e3779b97f4a7c15);
        let mut checked = 0;
        for _ in 0..20_000 {
            checked += assert_operands_equivalent(&mut e, &random_event(&mut rng));
        }
        assert!(checked > 100_000);
    }

    #[test]
    fn test_field_sets_equivalent_scans() {
        let mut with = set_engine();
        let mut without = set_engine();
        // the same engine with every operand answered by its own regex
        without.build_sets();
        without.field_sets.clear();
        without.set_caches.clear();
        for r in without.rules.iter_mut() {
            for m in r.condition.operands_mut().matches_mut() {
                if let Match::Direct(d) = m {
                    *d.set_slot_mut() = None;
                }
            }
        }
        let mut rng = XorShift(42);
        for _ in 0..20_000 {
            let ev = random_event(&mut rng);
            assert_eq!(
                comparable(with.scan(&ev)),
                comparable(without.scan(&ev)),
                "{:?}",
                ev.fields
            );
        }
    }

    #[test]
    fn test_field_sets_adversarial() {
        let mut e = set_engine();
        let long_seg = "a".repeat(1 << 16);
        let bash_tail = format!("{}/bin/bash", "/x".repeat(1 << 15));
        let cases: Vec<FieldValue<'static>> = vec![
            // a huge string with near-misses everywhere
            FieldValue::String("/bin/bas".repeat(10_000).into()),
            FieldValue::String(long_seg.clone().into()),
            FieldValue::String(bash_tail.clone().into()),
            // many elements, the match at the very end
            FieldValue::Vector(
                (0..10_000)
                    .map(|i| FieldValue::String(format!("/usr/bin/tool{i}").into()))
                    .chain(std::iter::once(FieldValue::String("/bin/sh".into())))
                    .collect(),
            ),
            // a non-string element after and before matches
            FieldValue::Vector(vec![
                "/bin/sh".into(),
                FieldValue::Number(1.into()),
                "/usr/bin/curl".into(),
            ]),
            FieldValue::Vector(vec![FieldValue::Number(1.into()), "/bin/sh".into()]),
            // deeply nested lists
            (0..64).fold(FieldValue::String("/bin/bash".into()), |v, _| {
                FieldValue::Vector(vec![v])
            }),
            FieldValue::Vector(vec![]),
            FieldValue::String("".into()),
            FieldValue::String("/bin/sh\0/bin/bash\u{fffd}|memfd:".into()),
            FieldValue::Bool(true),
            FieldValue::Some,
        ];
        for v in cases {
            for f in [".exe", ".ancestors", ".cmd"] {
                let ev = AnyEvent {
                    fields: [(f, v.clone())].into_iter().collect(),
                };
                assert_operands_equivalent(&mut e, &ev);
            }
        }
    }
}
