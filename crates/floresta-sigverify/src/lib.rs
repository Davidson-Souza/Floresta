//! CPU-only, bounded Bitcoin signature batching with UltraFastSecp256k1.
//!
//! Clones share a bounded queue and up to eight dedicated OS workers; no Tokio
//! worker performs cryptography. Concurrent calls are coalesced for at most
//! 500 microseconds after a worker dequeues its first request. This is a collection
//! latency cap, not a guarantee against queueing behind other verification work.
//! [`BatchVerifier::submit`] queues work without waiting for signature results;
//! its completion runs on a crypto worker and must be quick and nonblocking.
//! [`BatchVerifier::verify`] is the blocking convenience for genuine dependencies.
//! Neither API belongs on an asynchronous executor's processing threads: bounded
//! queue admission can apply backpressure.
//!
//! # Native dependency and consensus boundary
//!
//! Building needs CMake >= 3.18, a C/C++20 compiler, and network access for the
//! first build. CMake downloads revision `a9f98e46918b490d57a4c8f0427d5f2d8ebc5c38`
//! of <https://github.com/shrec/UltrafastSecp256k1>, verifies the archive SHA256,
//! and builds only its static CPU engine. CMake's FetchContent cache can be
//! prepopulated for offline builds. No downloaded sources or binaries are vendored.
//! The checked-in native shim and source correction are part of the trusted
//! consensus implementation, not an interchangeable system-library dependency.
//!
//! ECDSA uses strict compact scalar and compressed-point parsing, then normalizes
//! high-S before the native batch API (high-S is not unconditionally invalid in
//! Bitcoin). The caller owns DER and script-flag policy. Schnorr uses BIP340
//! encoding; the pinned upstream's incorrect `s != 0` restriction is removed at
//! build time. Native lane selection is disabled so environment variables cannot
//! bypass that correction. Failed batches use upstream's individual failure
//! isolation. Successful Schnorr batches above upstream's 27-signature cutoff
//! also undergo deterministic native confirmation: randomized MSM acceptance
//! alone is not an exact consensus verdict. This confirmation has a throughput
//! cost; this experimental backend does not claim a measured speedup.
//!
//! Typed batch APIs avoid the upstream row APIs' process-global thread pool.
//! Every native context belongs to one worker; there is no GPU implementation.

use std::borrow::Cow;
use std::error::Error;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::panic::catch_unwind;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::SyncSender;
use std::sync::mpsc::{self};
use std::thread::JoinHandle;
use std::thread::{self};
use std::time::Duration;
use std::time::Instant;

use parking_lot::Mutex;

mod cpu;
pub use cpu::CpuBackend;

/// Maximum checks supplied to one backend invocation.
pub const MAX_BATCH_SIZE: usize = 1024;
/// Maximum checks retained by one queued chunk.
pub const REQUEST_CHUNK_SIZE: usize = 256;
/// Queue capacity in chunks, independent of the number of callers.
pub const QUEUE_CAPACITY: usize = 64;
const FLUSH_LATENCY: Duration = Duration::from_micros(500);
const MAX_CPU_WORKERS: usize = 8;

type VerificationResult = Result<Vec<bool>, VerificationError>;

/// Cryptographic input only. Signatures and messages use big-endian wire format.
#[derive(Clone, Debug)]
pub enum SignatureCheck {
    Ecdsa {
        message: [u8; 32],
        signature: [u8; 64],
        public_key: [u8; 33],
    },
    Schnorr {
        message: [u8; 32],
        signature: [u8; 64],
        public_key: [u8; 32],
    },
}

/// Infrastructure failures are distinct from invalid signatures (`Ok(false)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerificationError {
    NativeFailure,
    WorkerDisconnected,
    WorkerPanicked,
    InvalidWorkerCount,
    InvalidBackendOutput { expected: usize, actual: usize },
    Spawn(String),
}

impl fmt::Display for VerificationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NativeFailure => formatter.write_str("UltraFastSecp CPU backend failed"),
            Self::WorkerDisconnected => {
                formatter.write_str("signature verification worker disconnected")
            }
            Self::WorkerPanicked => formatter.write_str("signature verification backend panicked"),
            Self::InvalidWorkerCount => {
                formatter.write_str("signature verification requires 1 to 8 workers")
            }
            Self::InvalidBackendOutput { expected, actual } => {
                write!(
                    formatter,
                    "signature backend returned {actual} outcomes for {expected} checks"
                )
            }
            Self::Spawn(error) => write!(formatter, "could not start signature worker: {error}"),
        }
    }
}

impl Error for VerificationError {}

/// Computation boundary for CPU and future accelerator implementations.
///
/// A backend is owned by exactly one dedicated worker. It must return one exact
/// verdict per input, in order, and must not call back into its own worker pool
/// or depend on another queued job to finish. Failure must be an error, never
/// fabricated valid/invalid outcomes. The worker calls it with at most
/// [`MAX_BATCH_SIZE`] checks. Backend implementations are trusted consensus code.
pub trait VerificationBackend: Send + 'static {
    fn verify(&mut self, checks: &[SignatureCheck]) -> VerificationResult;
}

type Completion = Box<dyn FnOnce(VerificationResult) + Send + 'static>;

struct Request {
    checks: Vec<SignatureCheck>,
    offset: usize,
    batch: Arc<Batch>,
}

/// One logical submission owns every chunk and its single completion. Counting
/// all chunks before sending prevents a partial enqueue from invoking completion:
/// any failed send leaves at least one chunk outstanding, then cancels the batch.
struct Batch {
    state: Mutex<BatchState>,
}

struct BatchState {
    remaining: usize,
    outcomes: Vec<bool>,
    failure: Option<(usize, VerificationError)>,
    completion: Option<Completion>,
}

impl Batch {
    fn complete(&self, offset: usize, result: Result<Cow<'_, [bool]>, &VerificationError>) {
        let completed = {
            let mut state = self.state.lock();
            if state.completion.is_none() {
                return;
            }
            match result {
                Ok(outcomes) if state.failure.is_none() => {
                    if state.outcomes.is_empty() && state.remaining == 1 && offset == 0 {
                        state.outcomes = outcomes.into_owned();
                    } else {
                        state.outcomes[offset..offset + outcomes.len()].copy_from_slice(&outcomes);
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    if state
                        .failure
                        .as_ref()
                        .is_none_or(|(first, _)| offset < *first)
                    {
                        state.failure = Some((offset, error.clone()));
                    }
                }
            }
            state.remaining -= 1;
            if state.remaining != 0 {
                return;
            }
            let result = match state.failure.take() {
                Some((_, error)) => Err(error),
                None => Ok(std::mem::take(&mut state.outcomes)),
            };
            state
                .completion
                .take()
                .map(|completion| (completion, result))
        };
        if let Some((completion, result)) = completed {
            // Neither a user callback nor its panic may hold the receiver/batch
            // lock or interrupt delivery to another logical request.
            let _ = catch_unwind(AssertUnwindSafe(|| completion(result)));
        }
    }

    fn cancel(&self) {
        let completion = self.state.lock().completion.take();
        drop(completion);
    }
}

struct Shared {
    sender: Option<SyncSender<Request>>,
    workers: Vec<JoinHandle<()>>,
}

impl Drop for Shared {
    fn drop(&mut self) {
        // Disconnect before joining. Workers own no sender or Shared reference,
        // and completion callbacks must never wait for another queued request.
        self.sender.take();
        for worker in self.workers.drain(..) {
            // A callback may release the last verifier clone. That worker must
            // return naturally rather than attempt to join its own thread.
            if worker.thread().id() != thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}

/// Shared bounded verification service. Dropping its last handle joins workers.
#[derive(Clone)]
pub struct BatchVerifier {
    shared: Arc<Shared>,
}

impl BatchVerifier {
    /// Start a CPU-only pool, conservatively capped at eight native workers.
    pub fn new() -> Result<Self, VerificationError> {
        let workers = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(MAX_CPU_WORKERS);
        let backends = (0..workers)
            .map(|_| {
                CpuBackend::new().map(|backend| Box::new(backend) as Box<dyn VerificationBackend>)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::with_backends(backends)
    }

    /// Start workers with caller-supplied trusted computation backends.
    ///
    /// This is the future accelerator boundary, not an automatic CPU/GPU
    /// fallback. Between one and eight backends are required.
    pub fn with_backends(
        backends: Vec<Box<dyn VerificationBackend>>,
    ) -> Result<Self, VerificationError> {
        Self::start(backends, FLUSH_LATENCY)
    }

    fn start(
        backends: Vec<Box<dyn VerificationBackend>>,
        latency: Duration,
    ) -> Result<Self, VerificationError> {
        if backends.is_empty() || backends.len() > MAX_CPU_WORKERS {
            return Err(VerificationError::InvalidWorkerCount);
        }
        let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
        let receiver = Arc::new(Mutex::new(receiver));
        let mut shared = Shared {
            sender: Some(sender),
            workers: Vec::with_capacity(backends.len()),
        };
        for (index, backend) in backends.into_iter().enumerate() {
            let receiver = Arc::clone(&receiver);
            // On partial startup failure, Shared drops the sender and joins all
            // already-started workers before returning the error.
            let worker = thread::Builder::new()
                .name(format!("floresta-sig-{index}"))
                .spawn(move || run_worker(receiver, backend, latency))
                .map_err(|error| VerificationError::Spawn(error.to_string()))?;
            shared.workers.push(worker);
        }
        Ok(Self {
            shared: Arc::new(shared),
        })
    }

    /// Queue all checks without waiting for their cryptographic results.
    ///
    /// Checks move through a bounded chunk queue, so admission may block on queue
    /// capacity. Large submissions can execute on multiple workers concurrently;
    /// no chunk waits for the preceding chunk's result. Results retain input order.
    ///
    /// `Ok(())` transfers completion ownership to the workers: exactly one callback
    /// runs, including for an empty input or backend failure, possibly before this
    /// method returns. `Err` never invokes the callback, even after partial enqueue.
    /// Callbacks run outside all pool locks, must be quick and nonblocking, and
    /// must not submit to or synchronously wait on this pool.
    pub fn submit(
        &self,
        checks: Vec<SignatureCheck>,
        completion: impl FnOnce(VerificationResult) + Send + 'static,
    ) -> Result<(), VerificationError> {
        let sender = self
            .shared
            .sender
            .as_ref()
            .ok_or(VerificationError::WorkerDisconnected)?;
        let count = checks.len();
        let batch = Arc::new(Batch {
            state: Mutex::new(BatchState {
                remaining: count.div_ceil(REQUEST_CHUNK_SIZE).max(1),
                outcomes: if count <= REQUEST_CHUNK_SIZE {
                    Vec::new()
                } else {
                    vec![false; count]
                },
                failure: None,
                completion: Some(Box::new(completion)),
            }),
        });
        if count <= REQUEST_CHUNK_SIZE {
            if sender
                .send(Request {
                    checks,
                    offset: 0,
                    batch: Arc::clone(&batch),
                })
                .is_err()
            {
                batch.cancel();
                return Err(VerificationError::WorkerDisconnected);
            }
            return Ok(());
        }
        let mut checks = checks.into_iter();
        let mut offset = 0;
        while checks.len() != 0 {
            let chunk: Vec<_> = checks.by_ref().take(REQUEST_CHUNK_SIZE).collect();
            let length = chunk.len();
            if sender
                .send(Request {
                    checks: chunk,
                    offset,
                    batch: Arc::clone(&batch),
                })
                .is_err()
            {
                batch.cancel();
                return Err(VerificationError::WorkerDisconnected);
            }
            offset += length;
        }
        Ok(())
    }

    /// Block until every check completes, retaining the original input order.
    ///
    /// Use only when execution depends on the result; independent validation work
    /// should use [`Self::submit`] and continue executing instead.
    pub fn verify(&self, checks: Vec<SignatureCheck>) -> VerificationResult {
        if checks.is_empty() {
            return Ok(Vec::new());
        }
        let (response, result) = mpsc::sync_channel(1);
        self.submit(checks, move |outcomes| {
            let _ = response.send(outcomes);
        })?;
        result
            .recv()
            .map_err(|_| VerificationError::WorkerDisconnected)?
    }
}

fn run_worker(
    receiver: Arc<Mutex<Receiver<Request>>>,
    mut backend: Box<dyn VerificationBackend>,
    latency: Duration,
) {
    let mut checks = Vec::with_capacity(MAX_BATCH_SIZE);
    let mut responses = Vec::with_capacity(MAX_BATCH_SIZE);
    loop {
        checks.clear();
        responses.clear();
        {
            // Only collection is serialized. Release this guard before any
            // native computation or reply; other workers can compute in parallel.
            let receiver = receiver.lock();
            let Ok(first) = receiver.recv() else { return };
            let deadline = Instant::now() + latency;
            responses.push((first.checks.len(), first.offset, first.batch));
            checks.extend(first.checks);
            // Empty submissions also consume bounded routing slots.
            while checks.len() <= MAX_BATCH_SIZE - REQUEST_CHUNK_SIZE
                && responses.len() < MAX_BATCH_SIZE
            {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let Ok(next) = receiver.recv_timeout(remaining) else {
                    break;
                };
                responses.push((next.checks.len(), next.offset, next.batch));
                checks.extend(next.checks);
            }
        }
        let result = if checks.is_empty() {
            Ok(Vec::new())
        } else {
            catch_unwind(AssertUnwindSafe(|| backend.verify(&checks)))
                .unwrap_or(Err(VerificationError::WorkerPanicked))
        }
        .and_then(|outcomes| {
            if outcomes.len() == checks.len() {
                Ok(outcomes)
            } else {
                Err(VerificationError::InvalidBackendOutput {
                    expected: checks.len(),
                    actual: outcomes.len(),
                })
            }
        });
        match result {
            Ok(outcomes) if responses.len() == 1 => {
                if let Some((_, destination, batch)) = responses.pop() {
                    batch.complete(destination, Ok(Cow::Owned(outcomes)));
                }
            }
            Ok(outcomes) => {
                let mut offset = 0;
                for (length, destination, batch) in responses.drain(..) {
                    batch.complete(
                        destination,
                        Ok(Cow::Borrowed(&outcomes[offset..offset + length])),
                    );
                    offset += length;
                }
            }
            Err(error) => {
                for (length, destination, batch) in responses.drain(..) {
                    if length == 0 {
                        batch.complete(destination, Ok(Cow::Borrowed(&[])));
                    } else {
                        batch.complete(destination, Err(&error));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
