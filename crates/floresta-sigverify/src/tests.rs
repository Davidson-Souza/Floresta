use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use bitcoin::secp256k1::Keypair;
use bitcoin::secp256k1::Message;
use bitcoin::secp256k1::PublicKey;
use bitcoin::secp256k1::Secp256k1;
use bitcoin::secp256k1::SecretKey;
use bitcoin::secp256k1::{self};

use super::*;

fn ecdsa(index: u8) -> SignatureCheck {
    let secp = Secp256k1::new();
    let secret = SecretKey::from_slice(&[7; 32]).unwrap();
    let message = [index; 32];
    let signature = secp
        .sign_ecdsa(&Message::from_digest(message), &secret)
        .serialize_compact();
    SignatureCheck::Ecdsa {
        message,
        signature,
        public_key: PublicKey::from_secret_key(&secp, &secret).serialize(),
    }
}

fn schnorr(index: u8) -> SignatureCheck {
    let secp = Secp256k1::new();
    let keypair = Keypair::from_secret_key(&secp, &SecretKey::from_slice(&[11; 32]).unwrap());
    let message = [index; 32];
    let signature = *secp
        .sign_schnorr_no_aux_rand(&Message::from_digest(message), &keypair)
        .as_ref();
    SignatureCheck::Schnorr {
        message,
        signature,
        public_key: keypair.x_only_public_key().0.serialize(),
    }
}

fn reference(check: &SignatureCheck) -> bool {
    let secp = Secp256k1::verification_only();
    match check {
        SignatureCheck::Ecdsa {
            message,
            signature,
            public_key,
        } => {
            let Ok(mut signature) = secp256k1::ecdsa::Signature::from_compact(signature) else {
                return false;
            };
            let Ok(public_key) = PublicKey::from_slice(public_key) else {
                return false;
            };
            signature.normalize_s();
            secp.verify_ecdsa(&Message::from_digest(*message), &signature, &public_key)
                .is_ok()
        }
        SignatureCheck::Schnorr {
            message,
            signature,
            public_key,
        } => {
            let Ok(signature) = secp256k1::schnorr::Signature::from_slice(signature) else {
                return false;
            };
            let Ok(public_key) = secp256k1::XOnlyPublicKey::from_slice(public_key) else {
                return false;
            };
            secp.verify_schnorr(&signature, &Message::from_digest(*message), &public_key)
                .is_ok()
        }
    }
}

#[test]
fn native_mixed_results_match_individual_verification_and_order() {
    let verifier = BatchVerifier::new().unwrap();
    let mut checks = Vec::new();
    // Both algorithms exceed the native aggregate cutoffs, with a failed
    // candidate next to valid candidates just as CHECKMULTISIG can produce.
    for index in 0..128 {
        checks.push(ecdsa(index));
        checks.push(schnorr(index));
    }
    for index in (3..checks.len()).step_by(7) {
        match &mut checks[index] {
            SignatureCheck::Ecdsa { message, .. } | SignatureCheck::Schnorr { message, .. } => {
                message[0] ^= 1
            }
        }
    }
    let expected: Vec<_> = checks.iter().map(reference).collect();
    assert!(expected.contains(&true));
    assert!(expected.contains(&false));
    assert_eq!(verifier.verify(checks).unwrap(), expected);
}

#[test]
fn native_valid_large_batches_and_chunking() {
    let verifier = BatchVerifier::new().unwrap();
    for check in [ecdsa(1), schnorr(2)] {
        let count = MAX_BATCH_SIZE + REQUEST_CHUNK_SIZE + 1;
        assert_eq!(
            verifier.verify(vec![check; count]).unwrap(),
            vec![true; count]
        );
    }
    assert!(verifier.verify(Vec::new()).unwrap().is_empty());
}

#[test]
fn native_rejects_noncanonical_scalars_points_and_infinity() {
    let mut checks = Vec::new();
    for prototype in [ecdsa(1), schnorr(2)] {
        for fill in [0, 255] {
            let mut check = prototype.clone();
            match &mut check {
                SignatureCheck::Ecdsa { signature, .. }
                | SignatureCheck::Schnorr { signature, .. } => *signature = [fill; 64],
            }
            checks.push(check);
            let mut check = prototype.clone();
            match &mut check {
                SignatureCheck::Ecdsa { public_key, .. } => *public_key = [fill; 33],
                SignatureCheck::Schnorr { public_key, .. } => *public_key = [fill; 32],
            }
            checks.push(check);
        }
    }
    // Canonical compressed prefix with x >= p, and x=0 (not on the curve).
    for x in [[0; 32], [255; 32]] {
        let mut check = ecdsa(9);
        if let SignatureCheck::Ecdsa { public_key, .. } = &mut check {
            public_key[0] = 2;
            public_key[1..].copy_from_slice(&x);
        }
        checks.push(check);
    }
    let expected: Vec<_> = checks.iter().map(reference).collect();
    assert!(expected.iter().all(|valid| !valid));
    assert_eq!(
        BatchVerifier::new().unwrap().verify(checks).unwrap(),
        expected
    );
}

#[test]
fn high_s_is_valid_consensus_ecdsa() {
    let mut check = ecdsa(3);
    let order: [u8; 32] = [
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xfe, 0xba, 0xae, 0xdc, 0xe6, 0xaf, 0x48, 0xa0, 0x3b, 0xbf, 0xd2, 0x5e, 0x8c, 0xd0, 0x36,
        0x41, 0x41,
    ];
    if let SignatureCheck::Ecdsa { signature, .. } = &mut check {
        let mut borrow = 0i16;
        for index in (0..32).rev() {
            let difference = i16::from(order[index]) - i16::from(signature[32 + index]) - borrow;
            signature[32 + index] = difference as u8;
            borrow = i16::from(difference < 0);
        }
    }
    assert!(reference(&check));
    assert_eq!(
        BatchVerifier::new()
            .unwrap()
            .verify(vec![check; 64])
            .unwrap(),
        vec![true; 64]
    );
}

fn marker(valid: bool) -> SignatureCheck {
    SignatureCheck::Schnorr {
        message: [u8::from(valid); 32],
        signature: [0; 64],
        public_key: [0; 32],
    }
}

struct RecordingBackend {
    calls: Arc<Mutex<Vec<usize>>>,
    gate: Option<(SyncSender<()>, Receiver<()>)>,
    dropped: Arc<AtomicUsize>,
}

impl VerificationBackend for RecordingBackend {
    fn verify(&mut self, checks: &[SignatureCheck]) -> VerificationResult {
        self.calls.lock().push(checks.len());
        if let Some((entered, release)) = self.gate.take() {
            entered.send(()).unwrap();
            release.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        Ok(checks
            .iter()
            .map(|check| match check {
                SignatureCheck::Ecdsa { message, .. } | SignatureCheck::Schnorr { message, .. } => {
                    message[0] == 1
                }
            })
            .collect())
    }
}

impl Drop for RecordingBackend {
    fn drop(&mut self) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

fn enqueue(verifier: &BatchVerifier, checks: Vec<SignatureCheck>) -> Receiver<VerificationResult> {
    let (response, result) = mpsc::sync_channel(1);
    verifier
        .submit(checks, move |outcomes| {
            let _ = response.send(outcomes);
        })
        .unwrap();
    result
}

#[test]
fn combines_requests_routes_results_and_joins_without_reading_replies() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let dropped = Arc::new(AtomicUsize::new(0));
    let (entered, entry) = mpsc::sync_channel(1);
    let (release, resume) = mpsc::sync_channel(1);
    let backend = RecordingBackend {
        calls: calls.clone(),
        gate: Some((entered, resume)),
        dropped: dropped.clone(),
    };
    let verifier = BatchVerifier::start(vec![Box::new(backend)], Duration::from_millis(2)).unwrap();
    let warmup = enqueue(&verifier, vec![marker(true)]);
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    let first = enqueue(&verifier, vec![marker(true); 200]);
    let second = enqueue(&verifier, vec![marker(false); 200]);
    let third = enqueue(&verifier, vec![marker(true); 200]);
    // Dropped reply receivers must not kill a worker or block shutdown.
    drop(enqueue(&verifier, vec![marker(false)]));
    release.send(()).unwrap();
    // Join while buffered replies are unread, after all senders disconnect.
    drop(verifier);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    assert_eq!(warmup.recv().unwrap().unwrap(), vec![true]);
    assert_eq!(first.recv().unwrap().unwrap(), vec![true; 200]);
    assert_eq!(second.recv().unwrap().unwrap(), vec![false; 200]);
    assert_eq!(third.recv().unwrap().unwrap(), vec![true; 200]);
    assert_eq!(*calls.lock(), vec![1, 601]);
}

#[test]
fn native_work_is_parallel_not_serialized_by_the_receiver() {
    let (entered, entry) = mpsc::sync_channel(2);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut releases = Vec::new();
    let mut backends: Vec<Box<dyn VerificationBackend>> = Vec::new();
    for _ in 0..2 {
        let (release, resume) = mpsc::sync_channel(1);
        releases.push(release);
        backends.push(Box::new(RecordingBackend {
            calls: calls.clone(),
            gate: Some((entered.clone(), resume)),
            dropped: dropped.clone(),
        }));
    }
    let verifier = BatchVerifier::start(backends, Duration::from_millis(2)).unwrap();
    let responses: Vec<_> = (0..8)
        .map(|_| enqueue(&verifier, vec![marker(true); REQUEST_CHUNK_SIZE]))
        .collect();
    // Both backends must enter before either one is allowed to return.
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    for release in releases {
        release.send(()).unwrap();
    }
    for response in responses {
        assert!(
            response
                .recv()
                .unwrap()
                .unwrap()
                .into_iter()
                .all(|valid| valid)
        );
    }
    drop(verifier);
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
    assert!(calls.lock().iter().all(|count| *count <= MAX_BATCH_SIZE));
}

#[test]
fn cloned_callers_preserve_order_under_backpressure() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let backend = RecordingBackend {
        calls: calls.clone(),
        gate: None,
        dropped: Arc::new(AtomicUsize::new(0)),
    };
    let verifier = BatchVerifier::with_backends(vec![Box::new(backend)]).unwrap();
    thread::scope(|scope| {
        for caller in 0..QUEUE_CAPACITY + 8 {
            let verifier = verifier.clone();
            scope.spawn(move || {
                let expected: Vec<_> = (0..600).map(|index| (index + caller) % 3 == 0).collect();
                let checks = expected.iter().copied().map(marker).collect();
                assert_eq!(verifier.verify(checks).unwrap(), expected);
            });
        }
    });
    assert!(calls.lock().iter().all(|count| *count <= MAX_BATCH_SIZE));
}

struct FailingBackend;
impl VerificationBackend for FailingBackend {
    fn verify(&mut self, _: &[SignatureCheck]) -> VerificationResult {
        Err(VerificationError::NativeFailure)
    }
}

struct WrongLengthBackend;
impl VerificationBackend for WrongLengthBackend {
    fn verify(&mut self, _: &[SignatureCheck]) -> VerificationResult {
        Ok(Vec::new())
    }
}

struct PanickingBackend;
impl VerificationBackend for PanickingBackend {
    fn verify(&mut self, _: &[SignatureCheck]) -> VerificationResult {
        panic!("test backend failure")
    }
}

#[test]
fn errors_are_not_signature_verdicts() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VerificationError>();
    assert_send_sync::<BatchVerifier>();
    for (backend, expected) in [
        (
            Box::new(FailingBackend) as Box<dyn VerificationBackend>,
            VerificationError::NativeFailure,
        ),
        (
            Box::new(PanickingBackend),
            VerificationError::WorkerPanicked,
        ),
        (
            Box::new(WrongLengthBackend),
            VerificationError::InvalidBackendOutput {
                expected: 1,
                actual: 0,
            },
        ),
    ] {
        let verifier = BatchVerifier::with_backends(vec![backend]).unwrap();
        assert_eq!(verifier.verify(vec![marker(true)]), Err(expected));
    }
    assert!(matches!(
        BatchVerifier::with_backends(Vec::new()),
        Err(VerificationError::InvalidWorkerCount)
    ));
}

#[test]
fn disconnected_workers_propagate_failure() {
    let (sender, receiver) = mpsc::sync_channel(1);
    drop(receiver);
    let verifier = BatchVerifier {
        shared: Arc::new(Shared {
            sender: Some(sender),
            workers: Vec::new(),
        }),
    };
    assert_eq!(
        verifier.verify(vec![marker(true)]),
        Err(VerificationError::WorkerDisconnected)
    );
}

#[test]
fn one_large_submission_uses_parallel_workers_without_result_barriers() {
    let (entered, entry) = mpsc::sync_channel(2);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut releases = Vec::new();
    let mut backends: Vec<Box<dyn VerificationBackend>> = Vec::new();
    for _ in 0..2 {
        let (release, resume) = mpsc::sync_channel(1);
        releases.push(release);
        backends.push(Box::new(RecordingBackend {
            calls: calls.clone(),
            gate: Some((entered.clone(), resume)),
            dropped: dropped.clone(),
        }));
    }
    let verifier = BatchVerifier::start(backends, Duration::ZERO).unwrap();
    let expected: Vec<_> = (0..MAX_BATCH_SIZE * 3 + 7)
        .map(|index| index % 3 == 0)
        .collect();
    let response = enqueue(&verifier, expected.iter().copied().map(marker).collect());
    // Submission already returned despite neither worker having a result.
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(
        response.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    // The later worker may complete chunks before the earlier worker's first
    // result. The logical response still preserves the full original order.
    releases.pop().unwrap().send(()).unwrap();
    releases.pop().unwrap().send(()).unwrap();
    assert_eq!(
        response
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap(),
        expected
    );
    drop(verifier);
    assert_eq!(dropped.load(Ordering::SeqCst), 2);
    assert!(calls.lock().iter().all(|count| *count <= MAX_BATCH_SIZE));
}

#[test]
fn callback_large_batches_exceed_queue_capacity_and_complete_once() {
    let backend = RecordingBackend {
        calls: Arc::new(Mutex::new(Vec::new())),
        gate: None,
        dropped: Arc::new(AtomicUsize::new(0)),
    };
    let verifier = BatchVerifier::with_backends(vec![Box::new(backend)]).unwrap();
    let expected: Vec<_> = (0..REQUEST_CHUNK_SIZE * (QUEUE_CAPACITY + 3) + 1)
        .map(|index| index % 7 != 0)
        .collect();
    let response = enqueue(&verifier, expected.iter().copied().map(marker).collect());
    drop(verifier);
    assert_eq!(response.recv().unwrap().unwrap(), expected);
    assert!(matches!(
        response.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
}

#[test]
fn empty_submissions_complete_on_worker_without_calling_backend() {
    let verifier = BatchVerifier::with_backends(vec![Box::new(PanickingBackend)]).unwrap();
    let (response, result) = mpsc::sync_channel(1);
    verifier
        .submit(Vec::new(), move |outcomes| {
            let name = thread::current().name().unwrap().to_owned();
            response.send((outcomes, name)).unwrap();
        })
        .unwrap();
    let (outcomes, name) = result.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(outcomes, Ok(Vec::new()));
    assert!(name.starts_with("floresta-sig-"));
}

#[test]
fn panicking_callback_does_not_interrupt_other_completions() {
    let verifier = BatchVerifier::with_backends(vec![Box::new(FailingBackend)]).unwrap();
    let (called, callback) = mpsc::sync_channel(1);
    verifier
        .submit(vec![marker(true)], move |outcomes| {
            assert_eq!(outcomes, Err(VerificationError::NativeFailure));
            called.send(()).unwrap();
            panic!("test completion failure");
        })
        .unwrap();
    let result = enqueue(&verifier, vec![marker(false)]);
    callback.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        result.recv_timeout(Duration::from_secs(5)).unwrap(),
        Err(VerificationError::NativeFailure)
    );
}

#[test]
fn partial_enqueue_failure_never_calls_completion() {
    let (sender, receiver) = mpsc::sync_channel::<Request>(0);
    let verifier = BatchVerifier {
        shared: Arc::new(Shared {
            sender: Some(sender),
            workers: Vec::new(),
        }),
    };
    let accepted = thread::spawn(move || {
        let first = receiver.recv().unwrap();
        // Finish the accepted chunk before the next send fails. It must not
        // publish a partial success or consume the user's completion.
        first
            .batch
            .complete(first.offset, Ok(Cow::Owned(vec![true; first.checks.len()])));
        drop(receiver);
    });
    let completions = Arc::new(AtomicUsize::new(0));
    let called = completions.clone();
    assert_eq!(
        verifier.submit(vec![marker(true); REQUEST_CHUNK_SIZE + 1], move |_| {
            called.fetch_add(1, Ordering::SeqCst);
        }),
        Err(VerificationError::WorkerDisconnected)
    );
    accepted.join().unwrap();
    assert_eq!(completions.load(Ordering::SeqCst), 0);
}

#[test]
fn callback_can_release_last_verifier_handle() {
    let (entered, entry) = mpsc::sync_channel(1);
    let (release, resume) = mpsc::sync_channel(1);
    let backend = RecordingBackend {
        calls: Arc::new(Mutex::new(Vec::new())),
        gate: Some((entered, resume)),
        dropped: Arc::new(AtomicUsize::new(0)),
    };
    let verifier = BatchVerifier::with_backends(vec![Box::new(backend)]).unwrap();
    let last = verifier.clone();
    let (finished, finish) = mpsc::sync_channel(1);
    verifier
        .submit(vec![marker(true)], move |outcomes| {
            assert_eq!(outcomes, Ok(vec![true]));
            drop(last);
            finished.send(()).unwrap();
        })
        .unwrap();
    entry.recv_timeout(Duration::from_secs(5)).unwrap();
    drop(verifier);
    release.send(()).unwrap();
    finish.recv_timeout(Duration::from_secs(5)).unwrap();
}

#[test]
fn empty_callback_is_not_poisoned_by_coalesced_backend_failure() {
    let (sender, receiver) = mpsc::sync_channel(QUEUE_CAPACITY);
    let verifier = BatchVerifier {
        shared: Arc::new(Shared {
            sender: Some(sender),
            workers: Vec::new(),
        }),
    };
    // Prequeue both jobs so a single worker definitely coalesces them.
    let empty = enqueue(&verifier, Vec::new());
    let invalid = enqueue(&verifier, vec![marker(false)]);
    let receiver = Arc::new(Mutex::new(receiver));
    let worker = thread::spawn(move || {
        run_worker(receiver, Box::new(FailingBackend), Duration::from_millis(2));
    });
    drop(verifier);
    worker.join().unwrap();
    assert_eq!(empty.recv().unwrap(), Ok(Vec::new()));
    assert_eq!(
        invalid.recv().unwrap(),
        Err(VerificationError::NativeFailure)
    );
}

#[test]
fn large_failed_submission_completes_once_after_all_chunks() {
    let verifier = BatchVerifier::with_backends(vec![Box::new(FailingBackend)]).unwrap();
    let result = enqueue(&verifier, vec![marker(true); REQUEST_CHUNK_SIZE * 5 + 1]);
    assert_eq!(
        result.recv_timeout(Duration::from_secs(5)).unwrap(),
        Err(VerificationError::NativeFailure)
    );
    assert!(matches!(
        result.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
}
