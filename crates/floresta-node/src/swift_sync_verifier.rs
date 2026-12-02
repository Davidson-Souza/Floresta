// SPDX-License-Identifier: MIT OR Apache-2.0

//! Node-owned dispatch for experimental full SwiftSync script verification.
//!
//! Reservations bound all prepared, queued and cryptographically pending blocks,
//! not just the dispatch queue. A slot is acquired before block preparation and
//! returned when its submitted checks drain. Success returns the slot before
//! notifying the node; failure notifies immediately while retaining the slot
//! until remaining work drains. Only the dispatch thread submits obligations.
//!
//! Dropping the last coordinator/slot closes the queue. Its detached dispatcher
//! drains accepted work, and callbacks retain their completion state until the
//! backend responds. Shutdown never joins a thread potentially backpressured by
//! a delayed crypto backend. Dropped work reports an explicit error, not success.

use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::thread;

use bitcoin::Txid;
use floresta_chain::pruned_utreexo::consensus::PreparedSwiftSyncBlock;
use floresta_chain::pruned_utreexo::consensus::SwiftSyncDelta;
use floresta_chain::pruned_utreexo::consensus::SwiftSyncVerificationSlot;
use floresta_chain::pruned_utreexo::consensus::SwiftSyncVerifier;
use floresta_chain::pruned_utreexo::error::BlockValidationErrors;
use floresta_chain::pruned_utreexo::error::BlockchainError;
use floresta_chain::pruned_utreexo::error::TransactionError;
use floresta_script::PendingScriptVerification;
use floresta_script::ScriptError;
use floresta_sigverify::BatchVerifier;
use parking_lot::Mutex;

const BLOCK_CAPACITY: usize = 64;
type CompletionCallback = Box<dyn FnOnce(Result<SwiftSyncDelta, BlockchainError>) + Send>;

/// Bounded node-owned dispatcher for experimental SwiftSync script checks.
///
/// Acquire work slots through [`SwiftSyncVerifier::try_reserve`] before preparing
/// blocks. Dropping the coordinator drains accepted work asynchronously.
pub struct SignatureCoordinator {
    queue: Arc<Queue>,
}

struct Queue {
    sender: mpsc::SyncSender<Work>,
    outstanding: Arc<AtomicUsize>,
}

struct Permit(Arc<AtomicUsize>);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Slot {
    queue: Arc<Queue>,
    permit: Permit,
}

struct Completion {
    callback: Option<CompletionCallback>,
    permit: Option<Permit>,
}

impl Completion {
    fn finish(mut self, result: Result<SwiftSyncDelta, BlockchainError>) {
        // A completion notification may immediately reserve the next block.
        self.permit.take();
        if let Some(callback) = self.callback.take() {
            callback(result);
        }
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        self.permit.take();
        if let Some(callback) = self.callback.take() {
            callback(Err(BlockchainError::BlockValidation(
                BlockValidationErrors::ScriptValidationError(
                    "SwiftSync signature coordinator stopped before completion".into(),
                ),
            )));
        }
    }
}

struct Work {
    delta: SwiftSyncDelta,
    checks: Vec<(Txid, PendingScriptVerification)>,
    completion: Completion,
}

struct BlockCompletion {
    remaining: usize,
    result: Option<Result<SwiftSyncDelta, BlockchainError>>,
    completion: Option<Completion>,
}

impl BlockCompletion {
    fn transaction_finished(state: &Mutex<Self>, txid: Txid, result: Result<(), ScriptError>) {
        let (failed, finished) = {
            let mut state = state.lock();
            let failed = if let Err(error) = result {
                if state.result.take().is_some() {
                    // Notify the node immediately, but retain admission until
                    // the remaining submitted work drains.
                    state
                        .completion
                        .as_mut()
                        .and_then(|completion| completion.callback.take())
                        .map(|callback| {
                            (
                                callback,
                                BlockchainError::TransactionError(TransactionError {
                                    txid,
                                    error: BlockValidationErrors::ScriptValidationError(
                                        error.to_string(),
                                    ),
                                }),
                            )
                        })
                } else {
                    None
                }
            } else {
                None
            };
            state.remaining -= 1;
            let finished = if state.remaining == 0 {
                state.completion.take().zip(state.result.take())
            } else {
                None
            };
            (failed, finished)
        };
        // Never hold the aggregate lock while calling out to the node.
        if let Some((callback, error)) = failed {
            callback(Err(error));
        }
        if let Some((completion, result)) = finished {
            completion.finish(result);
        }
    }
}

impl SignatureCoordinator {
    /// Starts a dedicated dispatcher using the supplied shared crypto verifier.
    ///
    /// Returns an I/O error if the dispatcher thread cannot be started.
    pub fn new(verifier: &BatchVerifier) -> io::Result<Self> {
        let (sender, receiver) = mpsc::sync_channel(BLOCK_CAPACITY);
        let verifier = verifier.clone();
        // Deliberately do not join this thread on drop: submission can encounter
        // backend queue backpressure, but shutdown must not wait for crypto.
        thread::Builder::new()
            .name("floresta-swift-signatures".into())
            .spawn(move || {
                for work in receiver {
                    Self::dispatch(work, &verifier);
                }
            })?;
        Ok(Self {
            queue: Arc::new(Queue {
                sender,
                outstanding: Arc::new(AtomicUsize::new(0)),
            }),
        })
    }

    fn reserve(&self) -> Option<Slot> {
        let counter = &self.queue.outstanding;
        let mut count = counter.load(Ordering::Acquire);
        loop {
            if count >= BLOCK_CAPACITY {
                return None;
            }
            match counter.compare_exchange_weak(
                count,
                count + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => count = actual,
            }
        }
        Some(Slot {
            queue: Arc::clone(&self.queue),
            permit: Permit(Arc::clone(&self.queue.outstanding)),
        })
    }

    fn dispatch(work: Work, verifier: &BatchVerifier) {
        let Work {
            delta,
            checks,
            completion,
        } = work;
        if checks.is_empty() {
            completion.finish(Ok(delta));
            return;
        }
        let state = Arc::new(Mutex::new(BlockCompletion {
            remaining: checks.len(),
            result: Some(Ok(delta)),
            completion: Some(completion),
        }));
        for (txid, pending) in checks {
            let callback_state = Arc::clone(&state);
            if let Err(error) = pending.submit(verifier, move |result| {
                BlockCompletion::transaction_finished(&callback_state, txid, result);
            }) {
                // Rejected submissions do not call their completion callback.
                BlockCompletion::transaction_finished(&state, txid, Err(error));
            }
        }
    }
}

impl fmt::Debug for SignatureCoordinator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SignatureCoordinator")
            .field("capacity", &BLOCK_CAPACITY)
            .field(
                "outstanding",
                &self.queue.outstanding.load(Ordering::Acquire),
            )
            .finish_non_exhaustive()
    }
}

impl SwiftSyncVerifier for SignatureCoordinator {
    fn try_reserve(&self) -> Option<Box<dyn SwiftSyncVerificationSlot>> {
        self.reserve()
            .map(|slot| Box::new(slot) as Box<dyn SwiftSyncVerificationSlot>)
    }
}

impl Slot {
    fn submit_parts(
        self,
        delta: SwiftSyncDelta,
        checks: Vec<(Txid, PendingScriptVerification)>,
        callback: CompletionCallback,
    ) {
        let work = Work {
            delta,
            checks,
            completion: Completion {
                callback: Some(callback),
                permit: Some(self.permit),
            },
        };
        // Every queued item owns a reservation, so a live queue cannot be full:
        // this slot already holds one of its BLOCK_CAPACITY permits. On an
        // unexpected dispatcher exit, dropping rejected work reports failure.
        let _ = self.queue.sender.try_send(work);
    }
}

impl SwiftSyncVerificationSlot for Slot {
    fn submit(self: Box<Self>, block: PreparedSwiftSyncBlock, completion: CompletionCallback) {
        let (delta, checks) = block.into_parts();
        (*self).submit_parts(delta, checks, completion);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bitcoin::Amount;
    use bitcoin::OutPoint;
    use bitcoin::ScriptBuf;
    use bitcoin::Sequence;
    use bitcoin::Transaction;
    use bitcoin::TxIn;
    use bitcoin::TxOut;
    use bitcoin::Witness;
    use bitcoin::absolute::LockTime;
    use bitcoin::hashes::Hash;
    use bitcoin::opcodes::all::OP_CHECKSIG;
    use bitcoin::script::Builder;
    use bitcoin::script::PushBytesBuf;
    use bitcoin::secp256k1::Message;
    use bitcoin::secp256k1::Secp256k1;
    use bitcoin::secp256k1::SecretKey;
    use bitcoin::sighash::EcdsaSighashType;
    use bitcoin::sighash::SighashCache;
    use bitcoin::transaction::Version;
    use floresta_chain::swift_sync_agg::SwiftSyncAgg;
    use floresta_sigverify::CpuBackend;
    use floresta_sigverify::SignatureCheck;
    use floresta_sigverify::VerificationBackend;
    use floresta_sigverify::VerificationError;

    use super::*;

    const DEADLINE: Duration = Duration::from_secs(5);

    struct DelayedBackend {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    impl VerificationBackend for DelayedBackend {
        fn verify(&mut self, checks: &[SignatureCheck]) -> Result<Vec<bool>, VerificationError> {
            self.entered
                .send(())
                .map_err(|_| VerificationError::WorkerDisconnected)?;
            self.release
                .recv()
                .map_err(|_| VerificationError::WorkerDisconnected)?;
            Ok(vec![true; checks.len()])
        }
    }

    fn delta() -> SwiftSyncDelta {
        SwiftSyncDelta {
            aggregator_delta: SwiftSyncAgg::zero(),
            unspent_amount: Amount::from_sat(1),
            utreexo_adds: Vec::new(),
        }
    }

    fn pending(verifier: &BatchVerifier, invalid: bool) -> (Txid, PendingScriptVerification) {
        let secp = Secp256k1::new();
        let key = SecretKey::from_slice(&[1; 32]).unwrap();
        let public_key = bitcoin::PublicKey::new(key.public_key(&secp));
        let prevout = TxOut {
            value: Amount::from_sat(10),
            script_pubkey: Builder::new()
                .push_key(&public_key)
                .push_opcode(OP_CHECKSIG)
                .into_script(),
        };
        let mut tx = Transaction {
            version: Version::TWO,
            lock_time: LockTime::ZERO,
            input: vec![TxIn {
                previous_output: OutPoint::new(Txid::from_byte_array([1; 32]), 0),
                script_sig: ScriptBuf::new(),
                sequence: Sequence::MAX,
                witness: Witness::new(),
            }],
            output: vec![TxOut {
                value: Amount::from_sat(9),
                script_pubkey: ScriptBuf::new(),
            }],
        };
        let sighash = SighashCache::new(&tx)
            .legacy_signature_hash(0, &prevout.script_pubkey, EcdsaSighashType::All.to_u32())
            .unwrap();
        let signature = secp.sign_ecdsa(&Message::from_digest(sighash.to_byte_array()), &key);
        let mut signature = signature.serialize_der().to_vec();
        signature.push(EcdsaSighashType::All.to_u32() as u8);
        tx.input[0].script_sig = Builder::new()
            .push_slice(PushBytesBuf::try_from(signature).unwrap())
            .into_script();
        if invalid {
            tx.output[0].value = Amount::from_sat(8);
        }
        let pending = floresta_script::prepare_transaction(&tx, &[&prevout], 0, verifier).unwrap();
        (tx.compute_txid(), pending)
    }

    #[test]
    fn reservations_bound_pending_blocks_and_release_on_drop() {
        let verifier =
            BatchVerifier::with_backends(vec![Box::new(CpuBackend::new().unwrap())]).unwrap();
        let coordinator = SignatureCoordinator::new(&verifier).unwrap();
        let mut slots: Vec<_> = (0..BLOCK_CAPACITY)
            .map(|_| coordinator.try_reserve().unwrap())
            .collect();
        assert!(coordinator.try_reserve().is_none());
        slots.pop();
        assert!(coordinator.try_reserve().is_some());
    }

    #[test]
    fn delayed_crypto_does_not_block_dispatch_or_coordinator_shutdown() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let verifier = BatchVerifier::with_backends(vec![Box::new(DelayedBackend {
            entered: entered_tx,
            release: release_rx,
        })])
        .unwrap();
        let coordinator = SignatureCoordinator::new(&verifier).unwrap();
        let checks = vec![pending(&verifier, false), pending(&verifier, false)];
        let (completed_tx, completed_rx) = mpsc::channel();
        coordinator.reserve().unwrap().submit_parts(
            delta(),
            checks,
            Box::new(move |result| completed_tx.send(result).unwrap()),
        );
        entered_rx.recv_timeout(DEADLINE).unwrap();
        assert!(matches!(
            completed_rx.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));

        // All remaining reservations stay usable while crypto is stalled; the
        // outstanding block's permit must not be released at dispatch time.
        let mut slots: Vec<_> = (1..BLOCK_CAPACITY)
            .map(|_| coordinator.reserve().unwrap())
            .collect();
        assert!(coordinator.try_reserve().is_none());
        let (empty_tx, empty_rx) = mpsc::channel();
        slots.pop().unwrap().submit_parts(
            delta(),
            Vec::new(),
            Box::new(move |result| empty_tx.send(result).unwrap()),
        );
        empty_rx.recv_timeout(DEADLINE).unwrap().unwrap();
        assert!(coordinator.try_reserve().is_some());
        drop(slots);

        // A queued, accepted empty block must survive closing the last sender.
        let (drained_tx, drained_rx) = mpsc::channel();
        coordinator.reserve().unwrap().submit_parts(
            delta(),
            Vec::new(),
            Box::new(move |result| drained_tx.send(result).unwrap()),
        );
        let (dropped_tx, dropped_rx) = mpsc::channel();
        let dropper = thread::spawn(move || {
            drop(coordinator);
            dropped_tx.send(()).unwrap();
        });
        dropped_rx.recv_timeout(DEADLINE).unwrap();
        drained_rx.recv_timeout(DEADLINE).unwrap().unwrap();
        dropper.join().unwrap();

        // At most two backend batches are needed. Releasing them does not
        // require the coordinator to remain alive.
        release_tx.send(()).unwrap();
        let _ = release_tx.send(());
        let result = completed_rx.recv_timeout(DEADLINE).unwrap().unwrap();
        assert_eq!(result.unspent_amount, Amount::from_sat(1));
        assert!(matches!(
            completed_rx.try_recv(),
            Err(mpsc::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn invalid_signature_reaches_transaction_error_callback() {
        let verifier =
            BatchVerifier::with_backends(vec![Box::new(CpuBackend::new().unwrap())]).unwrap();
        let coordinator = SignatureCoordinator::new(&verifier).unwrap();
        let check = pending(&verifier, true);
        let txid = check.0;
        let (sender, receiver) = mpsc::channel();
        coordinator.reserve().unwrap().submit_parts(
            delta(),
            vec![check],
            Box::new(move |result| sender.send(result).unwrap()),
        );
        match receiver.recv_timeout(DEADLINE).unwrap() {
            Err(BlockchainError::TransactionError(error)) => {
                assert_eq!(error.txid, txid);
                assert!(matches!(
                    error.error,
                    BlockValidationErrors::ScriptValidationError(_)
                ));
            }
            other => panic!("expected invalid signature, received {other:?}"),
        }
        assert!(coordinator.try_reserve().is_some());
    }

    #[test]
    fn failure_notifies_immediately_but_success_waits_for_every_transaction() {
        for invalid in [false, true] {
            let outstanding = Arc::new(AtomicUsize::new(1));
            let observed = Arc::clone(&outstanding);
            let (sender, receiver) = mpsc::channel();
            let state = Mutex::new(BlockCompletion {
                remaining: 2,
                result: Some(Ok(delta())),
                completion: Some(Completion {
                    callback: Some(Box::new(move |result| {
                        assert_eq!(observed.load(Ordering::Acquire), usize::from(invalid));
                        sender.send(result).unwrap();
                    })),
                    permit: Some(Permit(Arc::clone(&outstanding))),
                }),
            });
            let txid = Txid::from_byte_array([2; 32]);
            let result = if invalid {
                Err(ScriptError::Rule("EVAL_FALSE"))
            } else {
                Ok(())
            };
            BlockCompletion::transaction_finished(&state, txid, result);
            if invalid {
                assert!(matches!(receiver.recv_timeout(DEADLINE).unwrap(),
                    Err(BlockchainError::TransactionError(error)) if error.txid == txid));
            } else {
                assert!(matches!(
                    receiver.try_recv(),
                    Err(mpsc::TryRecvError::Empty)
                ));
            }
            assert_eq!(outstanding.load(Ordering::Acquire), 1);
            BlockCompletion::transaction_finished(&state, Txid::from_byte_array([3; 32]), Ok(()));
            assert_eq!(outstanding.load(Ordering::Acquire), 0);
            if !invalid {
                receiver.recv_timeout(DEADLINE).unwrap().unwrap();
            }
            assert!(matches!(
                receiver.try_recv(),
                Err(mpsc::TryRecvError::Disconnected)
            ));
        }
    }

    #[test]
    fn abandoned_work_reports_failure_and_returns_its_reservation() {
        let outstanding = Arc::new(AtomicUsize::new(1));
        let (sender, receiver) = mpsc::channel();
        let work = Work {
            delta: delta(),
            checks: Vec::new(),
            completion: Completion {
                callback: Some(Box::new(move |result| sender.send(result).unwrap())),
                permit: Some(Permit(Arc::clone(&outstanding))),
            },
        };
        drop(work);
        assert!(receiver.recv_timeout(DEADLINE).unwrap().is_err());
        assert_eq!(outstanding.load(Ordering::Acquire), 0);
    }
}
