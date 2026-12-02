use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use bitcoin::Amount;
use bitcoin::OutPoint;
use bitcoin::ScriptBuf;
use bitcoin::Sequence;
use bitcoin::TxIn;
use bitcoin::absolute;
use bitcoin::key::TapTweak;
use bitcoin::secp256k1::Keypair;
use bitcoin::secp256k1::Message;
use bitcoin::secp256k1::PublicKey;
use bitcoin::secp256k1::SecretKey;
use bitcoin::sighash::Prevouts;
use bitcoin::sighash::SighashCache;
use bitcoin::sighash::TapSighashType;
use bitcoin::taproot::LeafVersion;
use bitcoin::taproot::TaprootBuilder;
use bitcoin::transaction;
use floresta_sigverify::SignatureCheck;
use floresta_sigverify::VerificationBackend;

use super::*;
use crate::deferred::Bytes;
use crate::deferred::Candidate;

static VERIFIER: LazyLock<BatchVerifier> = LazyLock::new(|| BatchVerifier::new().unwrap());

fn secret(value: u8) -> SecretKey {
    let mut bytes = [0u8; 32];
    bytes[31] = value;
    SecretKey::from_slice(&bytes).unwrap()
}

fn fixture(
    script_pubkey: ScriptBuf,
    script_sig: ScriptBuf,
    witness: Witness,
    value: Amount,
) -> (Transaction, TxOut) {
    let prevout = TxOut {
        value,
        script_pubkey,
    };
    let credit = Transaction {
        version: transaction::Version::ONE,
        lock_time: absolute::LockTime::ZERO,
        input: vec![TxIn {
            previous_output: OutPoint::null(),
            script_sig: ScriptBuf::from_bytes(vec![0, 0]),
            sequence: Sequence::MAX,
            witness: Witness::new(),
        }],
        output: vec![prevout.clone()],
    };
    let spend = Transaction {
        version: transaction::Version::ONE,
        lock_time: absolute::LockTime::ZERO,
        input: vec![TxIn {
            previous_output: OutPoint::new(credit.compute_txid(), 0),
            script_sig,
            sequence: Sequence::MAX,
            witness,
        }],
        output: vec![TxOut {
            value,
            script_pubkey: ScriptBuf::new(),
        }],
    };
    (spend, prevout)
}

fn decode_hex(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    hex.as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let digit = |byte: u8| match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10,
                _ => panic!("invalid hex"),
            };
            digit(pair[0]) * 16 + digit(pair[1])
        })
        .collect()
}

fn parse_script(text: &str) -> ScriptBuf {
    let mut result = Vec::new();
    for token in text.split_whitespace() {
        if let Some(hex) = token.strip_prefix("0x") {
            result.extend(decode_hex(hex));
        } else if token.starts_with('\'') && token.ends_with('\'') {
            result.extend(push_data(&token.as_bytes()[1..token.len() - 1]));
        } else if let Ok(number) = token.parse::<i64>() {
            result.extend(
                bitcoin::script::Builder::new()
                    .push_int(number)
                    .into_script()
                    .into_bytes(),
            );
        } else {
            let token = token.strip_prefix("OP_").unwrap_or(token);
            let alias = match token {
                "FALSE" => Some(0),
                "TRUE" => Some(81),
                "1NEGATE" => Some(79),
                "NOP2" | "CHECKLOCKTIMEVERIFY" => Some(177),
                "NOP3" | "CHECKSEQUENCEVERIFY" => Some(178),
                _ => None,
            };
            let opcode = alias
                .or_else(|| {
                    (0u8..=255).find(|opcode| {
                        bitcoin::opcodes::Opcode::from(*opcode)
                            .to_string()
                            .strip_prefix("OP_")
                            == Some(token)
                    })
                })
                .unwrap_or_else(|| panic!("unknown Core script token {token}"));
            result.push(opcode);
        }
    }
    ScriptBuf::from_bytes(result)
}

fn parse_flags(text: &str) -> u32 {
    text.split(',').fold(0, |mask, name| {
        mask | match name {
            "" | "NONE" => 0,
            "P2SH" => flags::P2SH,
            "STRICTENC" => flags::STRICTENC,
            "DERSIG" => flags::DERSIG,
            "LOW_S" => flags::LOW_S,
            "NULLDUMMY" => flags::NULLDUMMY,
            "SIGPUSHONLY" => flags::SIGPUSHONLY,
            "MINIMALDATA" => flags::MINIMALDATA,
            "DISCOURAGE_UPGRADABLE_NOPS" => flags::DISCOURAGE_UPGRADABLE_NOPS,
            "CLEANSTACK" => flags::CLEANSTACK,
            "CHECKLOCKTIMEVERIFY" => flags::CHECKLOCKTIMEVERIFY,
            "CHECKSEQUENCEVERIFY" => flags::CHECKSEQUENCEVERIFY,
            "WITNESS" => flags::WITNESS,
            "DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM" => flags::DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM,
            "MINIMALIF" => flags::MINIMALIF,
            "NULLFAIL" => flags::NULLFAIL,
            "WITNESS_PUBKEYTYPE" => flags::WITNESS_PUBKEYTYPE,
            "CONST_SCRIPTCODE" => flags::CONST_SCRIPTCODE,
            "TAPROOT" => flags::TAPROOT,
            "DISCOURAGE_UPGRADABLE_TAPROOT_VERSION" => flags::DISCOURAGE_UPGRADABLE_TAPROOT_VERSION,
            "DISCOURAGE_OP_SUCCESS" => flags::DISCOURAGE_OP_SUCCESS,
            "DISCOURAGE_UPGRADABLE_PUBKEYTYPE" => flags::DISCOURAGE_UPGRADABLE_PUBKEYTYPE,
            _ => panic!("unknown Core verification flag {name}"),
        }
    })
}

fn tap_script(script: &Script, leaf_version: LeafVersion) -> (ScriptBuf, Vec<u8>) {
    let secp = Secp256k1::new();
    let key = Keypair::from_secret_key(&secp, &secret(1))
        .x_only_public_key()
        .0;
    let info = TaprootBuilder::new()
        .add_leaf_with_ver(0, script.to_owned(), leaf_version)
        .unwrap()
        .finalize(&secp, key)
        .unwrap();
    let control = info
        .control_block(&(script.to_owned(), leaf_version))
        .unwrap()
        .serialize();
    (ScriptBuf::new_p2tr_tweaked(info.output_key()), control)
}

/// Unmodified Bitcoin Core vectors, vendored from the repository shipped in
/// libbitcoinkernel-sys 0.4.0. Upstream: bitcoin/bitcoin/src/test/data/script_tests.json.
/// Copyright/license are preserved alongside the JSON. All executable rows are
/// exercised, including auto-generated taproot control blocks, without skips.
#[test]
fn bitcoin_core_script_vectors() {
    let vectors: serde_json::Value =
        serde_json::from_str(include_str!("../tests/data/script_tests.json")).unwrap();
    let mut executed = 0;
    let mut failures = Vec::new();
    for (index, vector) in vectors.as_array().unwrap().iter().enumerate() {
        let fields = vector.as_array().unwrap();
        if fields.len() == 1 {
            continue;
        }
        let mut offset = 0;
        let mut witness = Vec::new();
        let mut value = Amount::ZERO;
        let mut generated_output = None;
        if let Some(items) = fields[0].as_array() {
            offset = 1;
            value = Amount::from_btc(items.last().unwrap().as_f64().unwrap()).unwrap();
            for item in &items[..items.len() - 1] {
                let text = item.as_str().unwrap();
                if let Some(script) = text.strip_prefix("#SCRIPT#") {
                    witness.push(parse_script(script).into_bytes());
                } else if text == "#CONTROLBLOCK#" {
                    let (output, control) = tap_script(
                        Script::from_bytes(witness.last().unwrap()),
                        LeafVersion::TapScript,
                    );
                    generated_output = Some(output);
                    witness.push(control);
                } else {
                    witness.push(decode_hex(text));
                }
            }
        }
        let script_sig = parse_script(fields[offset].as_str().unwrap());
        let text = fields[offset + 1].as_str().unwrap();
        let script_pubkey = if text == "0x51 0x20 #TAPROOTOUTPUT#" {
            generated_output.unwrap()
        } else {
            parse_script(text)
        };
        let mut flags = parse_flags(fields[offset + 2].as_str().unwrap());
        // Core's DoTest adds the prerequisite flags for CLEANSTACK.
        if flags & flags::CLEANSTACK != 0 {
            flags |= flags::P2SH | flags::WITNESS;
        }
        let expected = fields[offset + 3].as_str().unwrap() == "OK";
        let (tx, prevout) = fixture(
            script_pubkey,
            script_sig,
            Witness::from_slice(&witness),
            value,
        );
        let result = verify_transaction(&tx, &[&prevout], flags, &VERIFIER);
        if result.is_ok() != expected {
            failures.push(format!(
                "row {index}: expected {}, got {result:?}; {vector}",
                fields[offset + 3]
            ));
        }
        executed += 1;
    }
    assert!(executed > 1000);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn signature_job(valid: bool) -> SignatureCheck {
    let secp = Secp256k1::new();
    let message = Message::from_digest([7; 32]);
    let signature = secp.sign_ecdsa(&message, &secret(1)).serialize_compact();
    let public_key = PublicKey::from_secret_key(&secp, &secret(1)).serialize();
    SignatureCheck::Ecdsa {
        message: if valid { [7; 32] } else { [8; 32] },
        signature,
        public_key,
    }
}

#[test]
fn dropped_checks_never_reach_worker_and_duplicates_share_identity() {
    let mut work = Work::new(&VERIFIER);
    let _dropped = work.check(signature_job(false));
    work.finish().unwrap();
    assert!(work.submissions.is_empty());
    let live = work.check(signature_job(true));
    work.require(live.clone()).unwrap();
    work.require(live.clone()).unwrap();
    work.finish().unwrap();
    assert_eq!(work.submissions, vec![1]);
    assert_eq!(work.materialize(live).unwrap().as_slice(), [1]);
    assert_eq!(work.submissions, vec![1]);
}

#[test]
fn positive_requirements_are_batched_and_failure_cannot_be_dropped() {
    let mut work = Work::new(&VERIFIER);
    for valid in [true, true, false] {
        let result = work.check(signature_job(valid));
        work.require(result).unwrap();
    }
    assert!(work.submissions.is_empty());
    assert!(work.finish().is_err());
    assert_eq!(work.submissions, vec![3]);
}

#[test]
fn multisig_candidates_are_ordered_not_all_required_true() {
    let mut work = Work::new(&VERIFIER);
    let Value::Deferred(good) = work.check(signature_job(true)) else {
        unreachable!()
    };
    let Value::Deferred(bad) = work.check(signature_job(false)) else {
        unreachable!()
    };
    let result = work.multisig(
        vec![vec![Candidate::Check(bad), Candidate::Check(good)]],
        2,
        false,
    );
    work.require(result).unwrap();
    work.finish().unwrap();
    assert_eq!(work.submissions, vec![2]);

    let mut work = Work::new(&VERIFIER);
    // Unvisited keys may be malformed; visited keys may not, even if dropped.
    let skipped = work.multisig(
        vec![vec![
            Candidate::Constant(true),
            Candidate::EncodingError("PUBKEYTYPE"),
        ]],
        2,
        false,
    );
    work.require(skipped).unwrap();
    work.finish().unwrap();
    let _dropped = work.multisig(
        vec![vec![
            Candidate::Constant(false),
            Candidate::EncodingError("PUBKEYTYPE"),
        ]],
        2,
        false,
    );
    assert!(work.finish().is_err());
}

fn legacy_fixture(tail: &[u8], valid: bool) -> (Transaction, TxOut) {
    let secp = Secp256k1::new();
    let key = PublicKey::from_secret_key(&secp, &secret(1)).serialize();
    let mut script = push_data(&key);
    script.extend_from_slice(tail);
    let (mut tx, prevout) = fixture(
        ScriptBuf::from_bytes(script),
        ScriptBuf::new(),
        Witness::new(),
        Amount::ZERO,
    );
    let hash = SighashCache::new(&tx)
        .legacy_signature_hash(0, &prevout.script_pubkey, 1)
        .unwrap()
        .to_byte_array();
    let mut signature = secp
        .sign_ecdsa(
            &Message::from_digest(if valid { hash } else { [9; 32] }),
            &secret(1),
        )
        .serialize_der()
        .to_vec();
    signature.push(1);
    tx.input[0].script_sig = ScriptBuf::from_bytes(push_data(&signature));
    (tx, prevout)
}

fn legacy_execution(tail: &[u8], valid: bool) -> (Result<()>, Vec<usize>) {
    let (tx, prevout) = legacy_fixture(tail, valid);
    let prevouts = [&prevout];
    let mut signing = Signing::new(&tx, &prevouts, flags::DERSIG);
    let mut work = Work::new(&VERIFIER);
    let result = {
        let mut interpreter = Interpreter {
            signing: &mut signing,
            work: &mut work,
            input: 0,
            version: SigVersion::Base,
            annex: None,
            leaf: None,
            budget: 0,
        };
        let mut stack = Vec::new();
        interpreter
            .execute(tx.input[0].script_sig.as_bytes(), &mut stack)
            .and_then(|()| interpreter.execute(prevout.script_pubkey.as_bytes(), &mut stack))
            .and_then(|()| interpreter.work.require(top(&stack)?.clone()))
    }
    .and_then(|()| work.finish());
    (result, work.submissions)
}

#[test]
fn interpreter_dependencies_branch_drop_and_verify() {
    let (result, batches) = legacy_execution(&[172, 118, 107, 117, 108, 117, 81], false);
    result.unwrap();
    assert!(
        batches.is_empty(),
        "DUP/altstack/drop must not materialize a signature"
    );
    let (result, batches) = legacy_execution(&[172, 99, 0, 103, 81, 104], false);
    result.unwrap();
    assert_eq!(batches, vec![1], "IF must resolve false and select ELSE");
    let (result, batches) = legacy_execution(&[172, 145], false);
    result.unwrap();
    assert_eq!(
        batches,
        vec![1],
        "nonempty failed legacy CHECKSIG NOT is valid"
    );
    let (result, batches) = legacy_execution(&[173, 81], false);
    assert!(result.is_err());
    assert_eq!(batches, vec![1]);
    let (result, batches) = legacy_execution(&[172, 118, 105], true);
    result.unwrap();
    assert_eq!(batches, vec![1]);
}

const WITNESS_FLAGS: u32 = flags::P2SH | flags::WITNESS | flags::TAPROOT;

#[test]
fn tapscript_failure_is_mandatory_but_op_success_precedes_execution() {
    let key = Keypair::from_secret_key(&Secp256k1::new(), &secret(1))
        .x_only_public_key()
        .0
        .serialize();
    let mut script = push_data(&key);
    script.extend_from_slice(&[172, 117, 81]);
    let (output, control) = tap_script(Script::from_bytes(&script), LeafVersion::TapScript);
    let witness = Witness::from_slice(&[vec![1; 64], script, control]);
    let (tx, prevout) = fixture(output, ScriptBuf::new(), witness, Amount::ZERO);
    let pending = prepare_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).unwrap();
    assert!(pending.verify(&VERIFIER).is_err());

    let script = vec![106, 80, 78]; // RETURN, OP_SUCCESS80, truncated PUSHDATA4.
    let (output, control) = tap_script(Script::from_bytes(&script), LeafVersion::TapScript);
    let witness = Witness::from_slice(&[vec![0; 521], script, control]);
    let (tx, prevout) = fixture(output, ScriptBuf::new(), witness, Amount::ZERO);
    verify_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).unwrap();
    assert!(
        verify_transaction(
            &tx,
            &[&prevout],
            WITNESS_FLAGS | flags::DISCOURAGE_OP_SUCCESS,
            &VERIFIER
        )
        .is_err()
    );
}

#[test]
fn taproot_key_path_annex_and_explicit_default_rejection() {
    let secp = Secp256k1::new();
    let key = Keypair::from_secret_key(&secp, &secret(1));
    let tweaked = key.tap_tweak(&secp, None);
    let output = ScriptBuf::new_p2tr(&secp, key.x_only_public_key().0, None);
    let (mut tx, prevout) = fixture(
        output,
        ScriptBuf::new(),
        Witness::new(),
        Amount::from_sat(50_000),
    );
    let annex = [0x50, 1, 2, 3];
    let prevouts = [&prevout];
    let hash = SighashCache::new(&tx)
        .taproot_signature_hash(
            0,
            &Prevouts::All(&prevouts),
            Some(bitcoin::sighash::Annex::new(&annex).unwrap()),
            None,
            TapSighashType::Default,
        )
        .unwrap();
    let signature = secp.sign_schnorr_no_aux_rand(
        &Message::from_digest(hash.to_byte_array()),
        &tweaked.to_keypair(),
    );
    tx.input[0].witness = Witness::from_slice(&[signature.as_ref().to_vec(), annex.to_vec()]);
    verify_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).unwrap();
    let mut explicit_default = signature.as_ref().to_vec();
    explicit_default.push(0);
    tx.input[0].witness = Witness::from_slice(&[explicit_default, annex.to_vec()]);
    assert!(verify_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).is_err());
}

#[test]
fn legacy_single_bug_and_nonstandard_bip143_hash_type() {
    let (mut tx, prevout) = fixture(
        parse_script("1"),
        ScriptBuf::new(),
        Witness::new(),
        Amount::from_sat(123),
    );
    tx.output.clear();
    let mut one = [0u8; 32];
    one[0] = 1;
    assert_eq!(
        SighashCache::new(&tx)
            .legacy_signature_hash(0, &prevout.script_pubkey, 3)
            .unwrap()
            .to_byte_array(),
        one
    );

    let secp = Secp256k1::new();
    let mut signature = secp
        .sign_ecdsa(&Message::from_digest([1; 32]), &secret(1))
        .serialize_der()
        .to_vec();
    signature.push(0x04); // Undefined, consensus-valid, treated as ALL but hashed as 4.
    let prevouts = [&prevout];
    let mut signing = Signing::new(&tx, &prevouts, 0);
    let (message, _) = signing
        .prepare_ecdsa(0, &signature, &[81], SigVersion::WitnessV0)
        .unwrap()
        .unwrap();
    let mut encoded = Vec::new();
    SighashCache::new(&tx)
        .segwit_v0_encode_signing_data_to(
            &mut encoded,
            0,
            Script::from_bytes(&[81]),
            prevout.value,
            bitcoin::EcdsaSighashType::All,
        )
        .unwrap();
    let length = encoded.len();
    encoded[length - 4..].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        message,
        bitcoin::hashes::sha256d::Hash::hash(&encoded).to_byte_array()
    );
}

#[test]
fn numbers_and_find_delete_preserve_consensus_edges() {
    assert!(!deferred::truth(&[0x80]));
    assert!(!deferred::truth(&[0, 0x80]));
    assert!(deferred::truth(&[0x80, 0]));
    assert!(script::script_number(&[0x80], 4, true).is_err());
    assert_eq!(
        script::script_number(&[0xff, 0xff, 0xff, 0xff, 0], 5, false).unwrap(),
        0xffff_ffff
    );
    assert_eq!(
        Bytes::number(-0x7fff_ffff).as_slice(),
        [0xff, 0xff, 0xff, 0xff]
    );
    let (script, removed) = script::find_delete(&[2, 1, 2, 1, 2, 1, 2], &[1, 2]);
    assert!(removed);
    assert_eq!(script, [2, 1, 2]);
}

#[test]
fn tapscript_sighash_commits_annex_and_opcode_separator_position() {
    let secp = Secp256k1::new();
    let key = Keypair::from_secret_key(&secp, &secret(2));
    // The skipped push still occupies one opcode position. CODESEPARATOR is
    // position four, not its byte offset (the preceding push has 20 bytes).
    let mut script = vec![0, 99, 20];
    script.extend_from_slice(&[3; 20]);
    script.extend_from_slice(&[104, 171]);
    script.extend(push_data(&key.x_only_public_key().0.serialize()));
    script.push(172);
    let leaf = TapLeafHash::from_script(Script::from_bytes(&script), LeafVersion::TapScript);
    let (output, control) = tap_script(Script::from_bytes(&script), LeafVersion::TapScript);
    let (mut tx, prevout) = fixture(
        output,
        ScriptBuf::new(),
        Witness::new(),
        Amount::from_sat(1000),
    );
    let annex = vec![0x50, 7];
    let prevouts = [&prevout];
    let hash = SighashCache::new(&tx)
        .taproot_signature_hash(
            0,
            &Prevouts::All(&prevouts),
            Some(bitcoin::sighash::Annex::new(&annex).unwrap()),
            Some((leaf, 4)),
            TapSighashType::All,
        )
        .unwrap();
    let mut signature = secp
        .sign_schnorr_no_aux_rand(&Message::from_digest(hash.to_byte_array()), &key)
        .as_ref()
        .to_vec();
    signature.push(1);
    tx.input[0].witness =
        Witness::from_slice(&[signature.clone(), script.clone(), control.clone(), annex]);
    verify_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).unwrap();
    tx.input[0].witness = Witness::from_slice(&[signature, script, control, vec![0x50, 8]]);
    assert!(verify_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).is_err());
}

#[test]
fn witness_versions_resource_limits_and_lock_opcodes() {
    let (tx, prevout) = fixture(
        parse_script("2 0x02 0x1234"),
        ScriptBuf::new(),
        Witness::from_slice(&[vec![0; 1001]]),
        Amount::ZERO,
    );
    verify_transaction(&tx, &[&prevout], WITNESS_FLAGS, &VERIFIER).unwrap();
    assert!(
        verify_transaction(
            &tx,
            &[&prevout],
            WITNESS_FLAGS | flags::DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM,
            &VERIFIER
        )
        .is_err()
    );

    for (script, expected) in [
        ("0 IF CAT ENDIF 1", false),
        ("0 IF VERIF ENDIF 1", false),
        ("0 IF RETURN ENDIF 1", true),
        ("1 CHECKLOCKTIMEVERIFY DROP 1", false),
        ("1 CHECKSEQUENCEVERIFY DROP 1", false),
        ("2147483648 CHECKSEQUENCEVERIFY DROP 1", true),
    ] {
        let (tx, prevout) = fixture(
            parse_script(script),
            ScriptBuf::new(),
            Witness::new(),
            Amount::ZERO,
        );
        let flags = flags::CHECKLOCKTIMEVERIFY | flags::CHECKSEQUENCEVERIFY;
        assert_eq!(
            verify_transaction(&tx, &[&prevout], flags, &VERIFIER).is_ok(),
            expected,
            "{script}"
        );
    }
    let mut script = vec![97; 201];
    script.push(81);
    let (tx, prevout) = fixture(
        ScriptBuf::from_bytes(script.clone()),
        ScriptBuf::new(),
        Witness::new(),
        Amount::ZERO,
    );
    verify_transaction(&tx, &[&prevout], 0, &VERIFIER).unwrap();
    script.push(97);
    let (tx, prevout) = fixture(
        ScriptBuf::from_bytes(script),
        ScriptBuf::new(),
        Witness::new(),
        Amount::ZERO,
    );
    assert!(verify_transaction(&tx, &[&prevout], 0, &VERIFIER).is_err());
}

#[test]
fn malformed_der_is_not_confused_with_a_false_signature() {
    let secp = Secp256k1::new();
    let mut script = push_data(&PublicKey::from_secret_key(&secp, &secret(1)).serialize());
    script.extend_from_slice(&[172, 117, 81]);
    let (tx, prevout) = fixture(
        ScriptBuf::from_bytes(script),
        ScriptBuf::from_bytes(push_data(&[1, 2, 3])),
        Witness::new(),
        Amount::ZERO,
    );
    verify_transaction(&tx, &[&prevout], 0, &VERIFIER).unwrap();
    assert!(verify_transaction(&tx, &[&prevout], flags::DERSIG, &VERIFIER).is_err());
    assert!(verify_transaction(&tx, &[&prevout], flags::NULLFAIL, &VERIFIER).is_err());
}

struct DelayedBackend {
    calls: mpsc::Sender<usize>,
    release: Option<mpsc::Receiver<()>>,
    valid: bool,
}

impl VerificationBackend for DelayedBackend {
    fn verify(
        &mut self,
        checks: &[SignatureCheck],
    ) -> std::result::Result<Vec<bool>, VerificationError> {
        self.calls.send(checks.len()).unwrap();
        if let Some(release) = self.release.take() {
            release.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        Ok(vec![self.valid; checks.len()])
    }
}

#[test]
fn preparation_returns_owned_plan_before_delayed_final_verification() {
    fn assert_owned<T: Send + std::fmt::Debug + 'static>() {}
    assert_owned::<PendingScriptVerification>();

    let (calls, called) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let verifier = BatchVerifier::with_backends(vec![Box::new(DelayedBackend {
        calls,
        release: Some(resume),
        valid: false,
    })])
    .unwrap();
    let worker_verifier = verifier.clone();
    let (ready, prepared) = mpsc::channel();
    let worker = thread::spawn(move || {
        let (tx, prevout) = legacy_fixture(&[172], false);
        let pending = prepare_transaction(&tx, &[&prevout], flags::DERSIG, &worker_verifier);
        ready.send(pending).unwrap();
        // The transaction, prevout and execution worker's verifier handle die
        // here, before the coordinator submits the owned plan.
    });
    let pending = prepared
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    worker.join().unwrap();
    assert!(matches!(called.try_recv(), Err(mpsc::TryRecvError::Empty)));

    let (done, result) = mpsc::channel();
    pending
        .submit(&verifier, move |outcome| {
            done.send(outcome).unwrap();
        })
        .unwrap();
    assert_eq!(called.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
    assert!(matches!(result.try_recv(), Err(mpsc::TryRecvError::Empty)));
    release.send(()).unwrap();
    assert!(matches!(
        result.recv_timeout(Duration::from_secs(5)).unwrap(),
        Err(ScriptError::Rule("SIGNATURE_VERIFY"))
    ));
    assert!(matches!(
        result.try_recv(),
        Err(mpsc::TryRecvError::Disconnected)
    ));
}

#[test]
fn preparation_resolves_branch_dependencies_and_retains_their_results() {
    let (calls, called) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let verifier = BatchVerifier::with_backends(vec![Box::new(DelayedBackend {
        calls,
        release: Some(resume),
        valid: true,
    })])
    .unwrap();
    let worker_verifier = verifier.clone();
    let (ready, prepared) = mpsc::channel();
    let worker = thread::spawn(move || {
        // DUP leaves the same signature identity as a final obligation after IF
        // has materialized it. Completing the plan must not recheck that identity.
        let (tx, prevout) = legacy_fixture(&[172, 118, 99, 104], true);
        ready
            .send(prepare_transaction(
                &tx,
                &[&prevout],
                flags::DERSIG,
                &worker_verifier,
            ))
            .unwrap();
    });
    assert_eq!(called.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
    assert!(matches!(
        prepared.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    release.send(()).unwrap();
    let pending = prepared
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    worker.join().unwrap();
    let (done, result) = mpsc::channel();
    pending
        .submit(&verifier, move |outcome| {
            done.send(outcome).unwrap();
        })
        .unwrap();
    result
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .unwrap();
    assert!(matches!(called.try_recv(), Err(mpsc::TryRecvError::Empty)));
}

#[test]
fn owned_plans_preserve_multisig_negative_and_encoding_obligations() {
    let mut work = Work::new(&VERIFIER);
    let Value::Deferred(bad) = work.check(signature_job(false)) else {
        unreachable!()
    };
    let Value::Deferred(good) = work.check(signature_job(true)) else {
        unreachable!()
    };
    let result = work.multisig(
        vec![vec![Candidate::Check(bad), Candidate::Check(good)]],
        2,
        false,
    );
    work.require(result).unwrap();
    work.into_pending().verify(&VERIFIER).unwrap();

    let mut work = Work::new(&VERIFIER);
    let _dropped = work.multisig(vec![vec![Candidate::Constant(false)]], 1, true);
    assert!(matches!(
        work.into_pending().verify(&VERIFIER),
        Err(ScriptError::Rule("SIG_NULLFAIL"))
    ));

    let mut work = Work::new(&VERIFIER);
    let _dropped = work.multisig(
        vec![vec![
            Candidate::Constant(false),
            Candidate::EncodingError("PUBKEYTYPE"),
        ]],
        2,
        false,
    );
    let (done, result) = mpsc::channel();
    work.into_pending()
        .submit(&VERIFIER, move |outcome| {
            done.send(outcome).unwrap();
        })
        .unwrap();
    assert!(matches!(
        result.recv_timeout(Duration::from_secs(5)).unwrap(),
        Err(ScriptError::Rule("PUBKEYTYPE"))
    ));
}

#[test]
fn owned_plan_drops_unobserved_legacy_signatures() {
    let (calls, called) = mpsc::channel();
    let verifier = BatchVerifier::with_backends(vec![Box::new(DelayedBackend {
        calls,
        release: None,
        valid: false,
    })])
    .unwrap();
    let (tx, prevout) = legacy_fixture(&[172, 117, 81], false);
    let pending = prepare_transaction(&tx, &[&prevout], flags::DERSIG, &verifier).unwrap();
    pending.verify(&verifier).unwrap();
    assert!(matches!(called.try_recv(), Err(mpsc::TryRecvError::Empty)));
}
