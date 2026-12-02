//! Stack values retain stable dependency identities across DUP, PICK and moves.
//! Only observable dependencies and unconditional signature requirements reach
//! the backend. Multisig candidate checks are evidence, not positive obligations.

use std::sync::Arc;

use floresta_sigverify::BatchVerifier;
use floresta_sigverify::SignatureCheck;

use crate::Result;
use crate::ScriptError;

#[derive(Clone, Debug)]
pub(crate) enum Bytes {
    Small { data: [u8; 8], len: u8 },
    Shared(Arc<[u8]>),
}

impl Bytes {
    pub(crate) fn new(bytes: &[u8]) -> Self {
        if bytes.len() <= 8 {
            let mut data = [0; 8];
            data[..bytes.len()].copy_from_slice(bytes);
            Self::Small {
                data,
                len: bytes.len() as u8,
            }
        } else {
            Self::Shared(Arc::from(bytes))
        }
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Small { data, len } => &data[..usize::from(*len)],
            Self::Shared(data) => data,
        }
    }

    pub(crate) fn number(value: i64) -> Self {
        if value == 0 {
            return Self::new(&[]);
        }
        let mut magnitude = value.unsigned_abs();
        let mut data = [0; 8];
        let mut len = 0;
        while magnitude != 0 {
            data[len] = magnitude as u8;
            magnitude >>= 8;
            len += 1;
        }
        if data[len - 1] & 0x80 != 0 {
            data[len] = if value < 0 { 0x80 } else { 0 };
            len += 1;
        } else if value < 0 {
            data[len - 1] |= 0x80;
        }
        Self::Small {
            data,
            len: len as u8,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Value {
    Bytes(Bytes),
    Deferred(usize),
}

impl Value {
    pub(crate) fn bytes(bytes: &[u8]) -> Self {
        Self::Bytes(Bytes::new(bytes))
    }
    pub(crate) fn number(value: i64) -> Self {
        Self::Bytes(Bytes::number(value))
    }
}

pub(crate) fn truth(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .enumerate()
        .any(|(i, b)| *b != 0 && !(i + 1 == bytes.len() && *b == 0x80))
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Candidate {
    Constant(bool),
    Check(usize),
    EncodingError(&'static str),
}

#[derive(Debug)]
enum Check {
    Pending(SignatureCheck),
    Submitted,
    Resolved(bool),
}

#[derive(Debug)]
enum Node {
    Check(Check),
    Multisig {
        // Core walks the keys and signatures from the top of the stack.
        candidates: Vec<Vec<Candidate>>,
        key_count: usize,
        nullfail: bool,
        result: Option<bool>,
    },
}

/// Owned script obligations after interpretation, independent of the transaction,
/// prevouts and the verifier used for branch-dependent execution.
///
/// Preparing a plan is not successful script authorization. Consume it with
/// [`Self::verify`] or [`Self::submit`] before committing any validation effects.
#[derive(Debug)]
#[must_use = "script authorization is incomplete until the pending plan succeeds"]
pub struct PendingScriptVerification {
    nodes: Vec<Node>,
    required: Vec<(usize, bool)>,
}

pub(crate) struct Work<'a> {
    verifier: &'a BatchVerifier,
    pending: PendingScriptVerification,
    #[cfg(test)]
    pub(crate) submissions: Vec<usize>,
}

impl<'a> Work<'a> {
    pub(crate) fn new(verifier: &'a BatchVerifier) -> Self {
        Work {
            verifier,
            pending: PendingScriptVerification {
                nodes: Vec::new(),
                required: Vec::new(),
            },
            #[cfg(test)]
            submissions: Vec::new(),
        }
    }

    pub(crate) fn into_pending(self) -> PendingScriptVerification {
        self.pending
    }

    pub(crate) fn check(&mut self, check: SignatureCheck) -> Value {
        self.pending.check(check)
    }

    pub(crate) fn multisig(
        &mut self,
        candidates: Vec<Vec<Candidate>>,
        key_count: usize,
        nullfail: bool,
    ) -> Value {
        self.pending.multisig(candidates, key_count, nullfail)
    }

    pub(crate) fn require(&mut self, value: Value) -> Result<()> {
        self.pending.require(value)
    }

    pub(crate) fn materialize(&mut self, value: Value) -> Result<Bytes> {
        match value {
            Value::Bytes(bytes) => Ok(bytes),
            Value::Deferred(id) => {
                self.resolve(&[id])?;
                Ok(Bytes::number(i64::from(self.pending.evaluate(id)?)))
            }
        }
    }

    fn resolve(&mut self, roots: &[usize]) -> Result<()> {
        let (ids, checks) = self.pending.take_checks(roots);
        if checks.is_empty() {
            return Ok(());
        }
        #[cfg(test)]
        self.submissions.push(checks.len());
        let outcomes = self.verifier.verify(checks).map_err(ScriptError::Backend)?;
        self.pending.apply_results(ids, outcomes)
    }

    #[cfg(test)]
    pub(crate) fn finish(&mut self) -> Result<()> {
        let roots: Vec<_> = self.pending.required.iter().map(|(id, _)| *id).collect();
        self.resolve(&roots)?;
        self.pending.finish()
    }
}

impl PendingScriptVerification {
    /// Wait for outstanding obligations. Intended for synchronous validation
    /// callers, not block execution workers or asynchronous processing threads.
    pub fn verify(mut self, verifier: &BatchVerifier) -> Result<()> {
        let (ids, checks) = self.take_required_checks();
        let outcomes = verifier.verify(checks).map_err(ScriptError::Backend)?;
        self.apply_results(ids, outcomes)?;
        self.finish()
    }

    /// Queue outstanding checks without waiting for their cryptographic results.
    ///
    /// Queue capacity may apply bounded backpressure. On `Ok`, completion runs
    /// exactly once on a crypto worker, including empty plans and backend errors.
    /// It may run before this method returns and must be quick and nonblocking.
    /// On `Err`, completion is never called. A node-owned submission coordinator,
    /// not its event loop or block execution workers, should call this method.
    pub fn submit(
        mut self,
        verifier: &BatchVerifier,
        completion: impl FnOnce(Result<()>) + Send + 'static,
    ) -> Result<()> {
        let (ids, checks) = self.take_required_checks();
        verifier
            .submit(checks, move |outcomes| {
                let result = outcomes
                    .map_err(ScriptError::Backend)
                    .and_then(|outcomes| self.apply_results(ids, outcomes))
                    .and_then(|()| self.finish());
                completion(result);
            })
            .map_err(ScriptError::Backend)
    }

    pub(crate) fn check(&mut self, check: SignatureCheck) -> Value {
        let id = self.nodes.len();
        self.nodes.push(Node::Check(Check::Pending(check)));
        Value::Deferred(id)
    }

    pub(crate) fn multisig(
        &mut self,
        candidates: Vec<Vec<Candidate>>,
        key_count: usize,
        nullfail: bool,
    ) -> Value {
        let mandatory = nullfail
            || candidates
                .iter()
                .flatten()
                .any(|c| matches!(c, Candidate::EncodingError(_)));
        let id = self.nodes.len();
        self.nodes.push(Node::Multisig {
            candidates,
            key_count,
            nullfail,
            result: None,
        });
        if mandatory {
            self.required.push((id, false));
        }
        Value::Deferred(id)
    }

    pub(crate) fn require(&mut self, value: Value) -> Result<()> {
        match value {
            Value::Deferred(id) => self.required.push((id, true)),
            Value::Bytes(bytes) if !truth(bytes.as_slice()) => {
                return Err(ScriptError::Rule("EVAL_FALSE"));
            }
            Value::Bytes(_) => {}
        }
        Ok(())
    }

    fn collect(&self, id: usize, needed: &mut [bool]) {
        match &self.nodes[id] {
            Node::Check(check) => needed[id] = matches!(check, Check::Pending(_)),
            Node::Multisig {
                candidates, result, ..
            } if result.is_none() => {
                for candidate in candidates.iter().flatten() {
                    if let Candidate::Check(check) = candidate {
                        self.collect(*check, needed);
                    }
                }
            }
            Node::Multisig { .. } => {}
        }
    }

    fn take_checks(&mut self, roots: &[usize]) -> (Vec<usize>, Vec<SignatureCheck>) {
        let mut needed = vec![false; self.nodes.len()];
        for root in roots {
            self.collect(*root, &mut needed);
        }
        let mut ids = Vec::new();
        let mut checks = Vec::new();
        for (id, needed) in needed.into_iter().enumerate() {
            if needed {
                if let Node::Check(state) = &mut self.nodes[id] {
                    if let Check::Pending(check) = std::mem::replace(state, Check::Submitted) {
                        ids.push(id);
                        checks.push(check);
                    }
                }
            }
        }
        (ids, checks)
    }

    fn take_required_checks(&mut self) -> (Vec<usize>, Vec<SignatureCheck>) {
        let roots: Vec<_> = self.required.iter().map(|(id, _)| *id).collect();
        self.take_checks(&roots)
    }

    fn apply_results(&mut self, ids: Vec<usize>, results: Vec<bool>) -> Result<()> {
        if results.len() != ids.len() {
            return Err(ScriptError::Rule("BACKEND_RESULT_COUNT"));
        }
        for (id, verified) in ids.into_iter().zip(results) {
            if let Node::Check(state) = &mut self.nodes[id] {
                *state = Check::Resolved(verified);
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, id: usize) -> Result<bool> {
        let outcome = match &self.nodes[id] {
            Node::Check(Check::Resolved(result)) => return Ok(*result),
            Node::Check(_) => return Err(ScriptError::Rule("UNRESOLVED_SIGNATURE")),
            Node::Multisig {
                result: Some(result),
                ..
            } => return Ok(*result),
            Node::Multisig {
                candidates,
                key_count,
                nullfail,
                ..
            } => {
                let mut sig = 0;
                let mut key = 0;
                while sig < candidates.len() && candidates.len() - sig <= key_count - key {
                    let verified = match candidates[sig][key] {
                        Candidate::Constant(result) => result,
                        Candidate::EncodingError(error) => return Err(ScriptError::Rule(error)),
                        Candidate::Check(check) => match &self.nodes[check] {
                            Node::Check(Check::Resolved(result)) => *result,
                            _ => return Err(ScriptError::Rule("UNRESOLVED_SIGNATURE")),
                        },
                    };
                    sig += usize::from(verified);
                    key += 1;
                }
                let success = sig == candidates.len();
                if !success && *nullfail {
                    return Err(ScriptError::Rule("SIG_NULLFAIL"));
                }
                success
            }
        };
        if let Node::Multisig { result, .. } = &mut self.nodes[id] {
            *result = Some(outcome);
        }
        Ok(outcome)
    }

    fn finish(&mut self) -> Result<()> {
        for index in 0..self.required.len() {
            let (id, positive) = self.required[index];
            if !self.evaluate(id)? && positive {
                return Err(ScriptError::Rule("SIGNATURE_VERIFY"));
            }
        }
        Ok(())
    }
}
