//! Scan counters for profiling the engine, behind the `scan-stats` feature.
//!
//! Fork-only diagnostic code: it records, per thread, how often each rule and
//! each operand is evaluated, how many field lookups produce a vector, how
//! many vector elements are tested and how long each step takes. The
//! bookkeeping costs a few clock reads and vector updates per operand, so a
//! build with this feature must not be used to measure throughput, only to
//! attribute it.
//!
//! Counters are indexed by rule index in the engine and operand index in the
//! rule, as the engine knows them; [`report`] resolves them to names.

use std::{cell::RefCell, collections::BTreeMap, time::Instant};

use serde::Serialize;

use crate::Engine;

#[derive(Debug, Default, Clone)]
struct OperandCounters {
    evals: u64,
    true_: u64,
    errors: u64,
    // inclusive: a rule(name) operand includes its dependency
    nanos: u64,
    field_lookups: u64,
    lookup_nanos: u64,
    vector_collects: u64,
    vector_elements: u64,
    elements_tested: u64,
    match_nanos: u64,
}

#[derive(Debug, Default, Clone)]
struct RuleCounters {
    // top-level visits from the rule cache
    visits: u64,
    // evaluations of the condition (dependencies are memoized per scan)
    evals: u64,
    true_: u64,
    errors: u64,
    // dependency lookups answered from the per-scan memo
    memo_hits: u64,
    // dependency lookups refused by match-on
    match_on_skips: u64,
    // inclusive of dependencies evaluated for the first time
    nanos: u64,
}

#[derive(Debug, Default)]
struct Stats {
    scans: u64,
    scan_nanos: u64,
    by_event: BTreeMap<(String, i64), (u64, u64)>,
    rules: Vec<RuleCounters>,
    operands: Vec<Vec<OperandCounters>>,
    // rule being evaluated, innermost last
    rule_stack: Vec<usize>,
    // operand being evaluated, innermost last
    op_stack: Vec<(usize, usize)>,
}

thread_local! {
    static STATS: RefCell<Stats> = RefCell::new(Stats::default());
}

#[inline]
fn with<R>(f: impl FnOnce(&mut Stats) -> R) -> R {
    STATS.with(|s| f(&mut s.borrow_mut()))
}

#[inline]
fn rule_mut(s: &mut Stats, r: usize) -> &mut RuleCounters {
    if s.rules.len() <= r {
        s.rules.resize_with(r + 1, Default::default);
    }
    &mut s.rules[r]
}

#[inline]
fn op_mut(s: &mut Stats, r: usize, o: usize) -> &mut OperandCounters {
    if s.operands.len() <= r {
        s.operands.resize_with(r + 1, Default::default);
    }
    let ops = &mut s.operands[r];
    if ops.len() <= o {
        ops.resize_with(o + 1, Default::default);
    }
    &mut ops[o]
}

pub(crate) fn scan_done<S: AsRef<str>>(src: S, id: i64, start: Instant) {
    let ns = start.elapsed().as_nanos() as u64;
    with(|s| {
        s.scans += 1;
        s.scan_nanos += ns;
        let e = s.by_event.entry((src.as_ref().to_owned(), id)).or_default();
        e.0 += 1;
        e.1 += ns;
    })
}

pub(crate) fn rule_visit(r: usize) {
    with(|s| rule_mut(s, r).visits += 1)
}

pub(crate) fn rule_memo_hit(r: usize) {
    with(|s| rule_mut(s, r).memo_hits += 1)
}

pub(crate) fn rule_match_on_skip(r: usize) {
    with(|s| rule_mut(s, r).match_on_skips += 1)
}

pub(crate) fn rule_enter(r: usize) -> Instant {
    with(|s| s.rule_stack.push(r));
    Instant::now()
}

pub(crate) fn rule_exit<E>(r: usize, start: Instant, res: &Result<bool, E>) {
    let ns = start.elapsed().as_nanos() as u64;
    with(|s| {
        s.rule_stack.pop();
        let c = rule_mut(s, r);
        c.evals += 1;
        c.nanos += ns;
        match res {
            Ok(true) => c.true_ += 1,
            Ok(false) => {}
            Err(_) => c.errors += 1,
        }
    })
}

/// Returns the clock reading at the start of the operand, or None outside
/// of an engine scan (rules matched directly, in tests).
pub(crate) fn op_enter(o: usize) -> Option<Instant> {
    let inside = with(|s| {
        let r = *s.rule_stack.last()?;
        s.op_stack.push((r, o));
        Some(())
    });
    inside.map(|_| Instant::now())
}

pub(crate) fn op_exit<E>(start: Option<Instant>, res: &Result<bool, E>) {
    let Some(start) = start else { return };
    let ns = start.elapsed().as_nanos() as u64;
    with(|s| {
        let Some((r, o)) = s.op_stack.pop() else {
            return;
        };
        let c = op_mut(s, r, o);
        c.evals += 1;
        c.nanos += ns;
        match res {
            Ok(true) => c.true_ += 1,
            Ok(false) => {}
            Err(_) => c.errors += 1,
        }
    })
}

/// Records a field lookup of the current operand; `vector_len` is the number
/// of elements collected when the field is a list.
pub(crate) fn field_lookup(start: Instant, vector_len: Option<usize>) {
    let ns = start.elapsed().as_nanos() as u64;
    with(|s| {
        let Some(&(r, o)) = s.op_stack.last() else {
            return;
        };
        let c = op_mut(s, r, o);
        c.field_lookups += 1;
        c.lookup_nanos += ns;
        if let Some(n) = vector_len {
            c.vector_collects += 1;
            c.vector_elements += n as u64;
        }
    })
}

/// Records the value comparison of the current operand and the number of
/// list elements it tested.
pub(crate) fn value_match(time: std::time::Duration, elements_tested: u64) {
    let ns = time.as_nanos() as u64;
    with(|s| {
        let Some(&(r, o)) = s.op_stack.last() else {
            return;
        };
        let c = op_mut(s, r, o);
        c.match_nanos += ns;
        c.elements_tested += elements_tested;
    })
}

/// Clears this thread's counters.
pub fn reset() {
    with(|s| *s = Stats::default())
}

/// Counters of one operand, by name.
#[derive(Debug, Serialize)]
pub struct OperandReport {
    /// Rule name.
    pub rule: String,
    /// Operand name, with its `$`.
    pub operand: String,
    /// Operand expression, as the engine shows it.
    pub expr: String,
    /// Evaluations.
    pub evals: u64,
    /// Evaluations returning true.
    pub true_: u64,
    /// Evaluations returning an error.
    pub errors: u64,
    /// Time spent in the operand, inclusive of dependencies, in ns.
    pub nanos: u64,
    /// Field lookups.
    pub field_lookups: u64,
    /// Time spent looking fields up, including collecting lists, in ns.
    pub lookup_nanos: u64,
    /// Lookups that collected a list.
    pub vector_collects: u64,
    /// Elements in those lists.
    pub vector_elements: u64,
    /// List elements compared to the value.
    pub elements_tested: u64,
    /// Time spent comparing values, in ns.
    pub match_nanos: u64,
}

/// Counters of one rule, by name.
#[derive(Debug, Serialize)]
pub struct RuleReport {
    /// Rule name.
    pub rule: String,
    /// Rule type.
    pub ty: String,
    /// Top-level visits from the scan.
    pub visits: u64,
    /// Condition evaluations.
    pub evals: u64,
    /// Evaluations returning true.
    pub true_: u64,
    /// Evaluations returning an error.
    pub errors: u64,
    /// Dependency lookups answered by the per-scan memo.
    pub memo_hits: u64,
    /// Dependency lookups refused by match-on.
    pub match_on_skips: u64,
    /// Time spent evaluating, inclusive of dependencies, in ns.
    pub nanos: u64,
}

/// Scans of one event kind.
#[derive(Debug, Serialize)]
pub struct EventReport {
    /// Event source.
    pub source: String,
    /// Event id.
    pub id: i64,
    /// Scans.
    pub scans: u64,
    /// Time spent scanning, in ns.
    pub nanos: u64,
}

/// All counters of this thread, by name.
#[derive(Debug, Serialize)]
pub struct Report {
    /// Scans.
    pub scans: u64,
    /// Time spent scanning, in ns.
    pub scan_nanos: u64,
    /// Per event kind.
    pub events: Vec<EventReport>,
    /// Per rule.
    pub rules: Vec<RuleReport>,
    /// Per operand.
    pub operands: Vec<OperandReport>,
}

/// Resolves this thread's counters to the names of `engine`'s rules.
pub fn report(engine: &Engine) -> Report {
    with(|s| {
        let rules = engine.compiled_rules();
        let mut out = Report {
            scans: s.scans,
            scan_nanos: s.scan_nanos,
            events: s
                .by_event
                .iter()
                .map(|((src, id), (n, ns))| EventReport {
                    source: src.clone(),
                    id: *id,
                    scans: *n,
                    nanos: *ns,
                })
                .collect(),
            rules: vec![],
            operands: vec![],
        };
        for (i, c) in s.rules.iter().enumerate() {
            let Some(r) = rules.get(i) else { continue };
            out.rules.push(RuleReport {
                rule: r.name().into(),
                ty: format!("{:?}", r.ty()),
                visits: c.visits,
                evals: c.evals,
                true_: c.true_,
                errors: c.errors,
                memo_hits: c.memo_hits,
                match_on_skips: c.match_on_skips,
                nanos: c.nanos,
            });
        }
        for (i, ops) in s.operands.iter().enumerate() {
            let Some(r) = rules.get(i) else { continue };
            let operands = r.condition.operands();
            for (j, c) in ops.iter().enumerate() {
                let (name, expr) = operands.describe(j);
                out.operands.push(OperandReport {
                    rule: r.name().into(),
                    operand: name,
                    expr,
                    evals: c.evals,
                    true_: c.true_,
                    errors: c.errors,
                    nanos: c.nanos,
                    field_lookups: c.field_lookups,
                    lookup_nanos: c.lookup_nanos,
                    vector_collects: c.vector_collects,
                    vector_elements: c.vector_elements,
                    elements_tested: c.elements_tested,
                    match_nanos: c.match_nanos,
                });
            }
        }
        out
    })
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{Compiler, Event, FieldGetter, FieldNameIterator, FieldValue};

    struct Ev {
        exe: &'static str,
        ancestors: Vec<&'static str>,
    }

    impl<'f> FieldGetter<'f> for Ev {
        fn get_from_iter(&'f self, _: FieldNameIterator<'_>) -> Option<FieldValue<'f>> {
            unimplemented!()
        }

        fn get_from_path(&self, path: &crate::XPath) -> Option<FieldValue<'_>> {
            match path.to_string_lossy().as_ref() {
                ".exe" => Some(self.exe.into()),
                ".ancestors" => Some(FieldValue::Vector(
                    self.ancestors.iter().map(|&a| a.into()).collect(),
                )),
                _ => None,
            }
        }
    }

    impl<'e> Event<'e> for Ev {
        fn id(&self) -> i64 {
            1
        }

        fn source(&self) -> std::borrow::Cow<'_, str> {
            "test".into()
        }
    }

    #[test]
    fn test_counters() {
        let mut c = Compiler::new();
        c.load_rules_from_str(
            r#"
name: shell.dep
type: dependency
matches:
    $a_exe: .exe ~= '/bash$'
    $b_anc: .ancestors ~= '/bash$'
condition: any of them
---
name: a
matches:
    $d: rule(shell.dep)
condition: $d
---
name: b
matches:
    $d: rule(shell.dep)
condition: $d
"#,
        )
        .unwrap();
        let mut e = Engine::try_from(c).unwrap();

        reset();
        let ev = Ev {
            exe: "/usr/bin/true",
            ancestors: vec!["/sbin/init", "/usr/bin/bash", "/usr/bin/sudo"],
        };
        let sr = e.scan(&ev).unwrap();
        assert!(sr.includes_detection("a"));
        assert!(sr.includes_detection("b"));

        let r = report(&e);
        assert_eq!(r.scans, 1);
        let rule = |n: &str| r.rules.iter().find(|x| x.rule == n).unwrap();
        assert_eq!(rule("a").visits, 1);
        assert_eq!(rule("b").visits, 1);
        // evaluated once, then answered by the memo
        assert_eq!(rule("shell.dep").evals, 1);
        assert_eq!(rule("shell.dep").memo_hits, 1);

        let op = |n: &str| {
            r.operands
                .iter()
                .find(|x| x.rule == "shell.dep" && x.operand == n)
                .unwrap()
        };
        assert_eq!(op("$a_exe").evals, 1);
        assert_eq!(op("$a_exe").true_, 0);
        assert_eq!(op("$a_exe").vector_collects, 0);
        assert_eq!(op("$b_anc").evals, 1);
        assert_eq!(op("$b_anc").true_, 1);
        assert_eq!(op("$b_anc").expr, ".ancestors ~= '/bash$'");
        assert_eq!(op("$b_anc").vector_collects, 1);
        assert_eq!(op("$b_anc").vector_elements, 3);
        // operands of equal cost run in name order, and $b_anc stops at the
        // second element
        assert_eq!(op("$b_anc").elements_tested, 2);

        reset();
        assert_eq!(report(&e).scans, 0);
    }
}
