//! Experimental, opt-in Bitcoin Script validation in Rust.
//!
//! The caller supplies the consensus flags applicable to the block and the
//! actual spent outputs in transaction-input order. This module validates script
//! authorization only: transaction structure, values, absolute/relative finality,
//! block weight and aggregate signature-operation limits remain the chain
//! validator's responsibility. Coinbase transactions have no spent scripts and
//! must not be passed here.
//!
//! Legacy, P2SH, BIP143 and BIP341/BIP342 share a dependency-aware interpreter.
//! Stack moves and duplication preserve a deferred signature's identity. A byte
//! consumer (including IF, hashing, numeric operations and SIZE) waits for its
//! dependencies; VERIFY and final positive results instead accumulate obligations
//! across inputs. [`prepare_transaction`] returns those obligations as an owned
//! [`PendingScriptVerification`]; only its successful completion authorizes the
//! transaction. [`verify_transaction`] waits for them for synchronous callers.
//! A dropped legacy signature result is not an obligation;
//! nonempty tapscript signatures are unconditional obligations. Multisig verifies
//! candidate pairs in batches, then applies Core's ordered matching algorithm.
//!
//! This is an independent interpreter, not a call-through to libbitcoinkernel.
//! Sighash construction and EC parsing/taproot commitments use rust-bitcoin and
//! its libsecp256k1 primitives; signature equations run in floresta-sigverify's
//! dedicated CPU worker. The execution rules follow Bitcoin Core's MIT-licensed
//! `src/script/interpreter.cpp`, BIP16, BIP65, BIP66, BIP112, BIP141, BIP143,
//! BIP147, BIP341 and BIP342. This experimental implementation is not an audited
//! substitute for the default kernel backend.

mod deferred;
pub mod flags;
mod script;
mod signing;

use std::fmt;
use std::sync::LazyLock;

use bitcoin::Script;
use bitcoin::Transaction;
use bitcoin::TxOut;
use bitcoin::Witness;
use bitcoin::consensus::Encodable;
use bitcoin::hashes::Hash;
use bitcoin::hashes::HashEngine;
use bitcoin::hashes::sha256;
use bitcoin::secp256k1::Parity;
use bitcoin::secp256k1::Scalar;
use bitcoin::secp256k1::Secp256k1;
use bitcoin::secp256k1::VerifyOnly;
use bitcoin::secp256k1::XOnlyPublicKey;
use bitcoin::taproot::TapLeafHash;
use bitcoin::taproot::TapNodeHash;
use bitcoin::taproot::TapTweakHash;
pub use deferred::PendingScriptVerification;
use deferred::Value;
use deferred::Work;
use floresta_sigverify::BatchVerifier;
use floresta_sigverify::VerificationError;
use script::Interpreter;
use script::SigVersion;
use script::instruction;
use script::op_success;
use script::pop;
use script::push_data;
use script::push_only;
use script::top;
use signing::Signing;

type Result<T, E = ScriptError> = std::result::Result<T, E>;

/// Script rejection or failure of the cryptographic worker. Backend failures
/// never become a successful or merely-false signature result.
#[derive(Debug)]
pub enum ScriptError {
    Rule(&'static str),
    Backend(VerificationError),
}

impl fmt::Display for ScriptError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rule(rule) => write!(formatter, "script validation failed: {rule}"),
            Self::Backend(error) => {
                write!(formatter, "signature verification worker failed: {error}")
            }
        }
    }
}

impl std::error::Error for ScriptError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Backend(error) => Some(error),
            Self::Rule(_) => None,
        }
    }
}

/// Validate every input, waiting for all required cryptographic jobs before
/// returning success. Prevouts are borrowed; no UTXO scripts are cloned.
///
/// Unknown flag bits are rejected rather than silently weakening validation.
/// Historic consensus behavior is selected only by the supplied flag mask.
pub fn verify_transaction(
    tx: &Transaction,
    prevouts: &[&TxOut],
    flags: u32,
    verifier: &BatchVerifier,
) -> Result<()> {
    prepare_transaction(tx, prevouts, flags, verifier)?.verify(verifier)
}

/// Execute every input and retain outstanding authorization obligations.
///
/// Only byte/branch dependencies wait for cryptographic results during execution.
/// The returned plan owns its checks and requirements without borrowing the
/// transaction or prevouts. Success here does not authorize validation effects:
/// the caller must complete the plan first. Flags and prevouts follow the same
/// contract as [`verify_transaction`].
pub fn prepare_transaction(
    tx: &Transaction,
    prevouts: &[&TxOut],
    flags: u32,
    verifier: &BatchVerifier,
) -> Result<PendingScriptVerification> {
    if tx.input.len() != prevouts.len() {
        return Err(ScriptError::Rule("PREVOUT_COUNT"));
    }
    if flags & !flags::ALL != 0 {
        return Err(ScriptError::Rule("UNKNOWN_FLAGS"));
    }
    let mut signing = Signing::new(tx, prevouts, flags);
    let mut work = Work::new(verifier);
    for (input, prevout) in prevouts.iter().enumerate() {
        let txin = &tx.input[input];
        let script_sig = txin.script_sig.as_bytes();
        let script_pubkey = prevout.script_pubkey.as_bytes();
        if flags & flags::SIGPUSHONLY != 0 && !push_only(script_sig) {
            return Err(ScriptError::Rule("SIG_PUSHONLY"));
        }
        let p2sh = flags & flags::P2SH != 0 && prevout.script_pubkey.is_p2sh();
        let mut interpreter = Interpreter {
            signing: &mut signing,
            work: &mut work,
            input,
            version: SigVersion::Base,
            annex: None,
            leaf: None,
            budget: 0,
        };
        let mut stack = Vec::new();
        interpreter.execute(script_sig, &mut stack)?;
        let saved = if p2sh { Some(stack.clone()) } else { None };
        interpreter.execute(script_pubkey, &mut stack)?;
        interpreter.work.require(top(&stack)?.clone())?;
        let mut had_witness = false;
        if flags & flags::WITNESS != 0 {
            if let Some((version, program)) = witness_program(script_pubkey) {
                had_witness = true;
                if !script_sig.is_empty() {
                    return Err(ScriptError::Rule("WITNESS_MALLEATED"));
                }
                verify_witness(&mut interpreter, &txin.witness, version, program, false)?;
                stack.truncate(1);
            }
        }
        if let Some(mut redeemed) = saved {
            if !push_only(script_sig) {
                return Err(ScriptError::Rule("SIG_PUSHONLY"));
            }
            let redeem = interpreter.work.materialize(pop(&mut redeemed)?)?;
            interpreter.execute(redeem.as_slice(), &mut redeemed)?;
            interpreter.work.require(top(&redeemed)?.clone())?;
            if flags & flags::WITNESS != 0 {
                if let Some((version, program)) = witness_program(redeem.as_slice()) {
                    had_witness = true;
                    if script_sig != push_data(redeem.as_slice()) {
                        return Err(ScriptError::Rule("WITNESS_MALLEATED_P2SH"));
                    }
                    verify_witness(&mut interpreter, &txin.witness, version, program, true)?;
                    redeemed.truncate(1);
                }
            }
            stack = redeemed;
        }
        if flags & flags::CLEANSTACK != 0 && stack.len() != 1 {
            return Err(ScriptError::Rule("CLEANSTACK"));
        }
        if flags & flags::WITNESS != 0 && !had_witness && !txin.witness.is_empty() {
            return Err(ScriptError::Rule("WITNESS_UNEXPECTED"));
        }
    }
    Ok(work.into_pending())
}

fn witness_program(script: &[u8]) -> Option<(u8, &[u8])> {
    if !(4..=42).contains(&script.len()) {
        return None;
    }
    let version = match script[0] {
        0 => 0,
        81..=96 => script[0] - 80,
        _ => return None,
    };
    if usize::from(script[1]) + 2 != script.len() {
        return None;
    }
    Some((version, &script[2..]))
}

fn verify_witness<'tx>(
    interpreter: &mut Interpreter<'_, 'tx, '_>,
    witness: &'tx Witness,
    version: u8,
    program: &[u8],
    p2sh: bool,
) -> Result<()> {
    let flags = interpreter.signing.flags;
    if version == 0 {
        interpreter.version = SigVersion::WitnessV0;
        match program.len() {
            32 => {
                let mut items: Vec<_> = witness.iter().collect();
                let script = items
                    .pop()
                    .ok_or(ScriptError::Rule("WITNESS_PROGRAM_WITNESS_EMPTY"))?;
                if sha256::Hash::hash(script).as_byte_array() != program {
                    return Err(ScriptError::Rule("WITNESS_PROGRAM_MISMATCH"));
                }
                execute_witness(interpreter, script, &items)
            }
            20 => {
                if witness.len() != 2 {
                    return Err(ScriptError::Rule("WITNESS_PROGRAM_MISMATCH"));
                }
                let mut script = [0u8; 25];
                script[..3].copy_from_slice(&[118, 169, 20]);
                script[3..23].copy_from_slice(program);
                script[23..].copy_from_slice(&[136, 172]);
                let items: Vec<_> = witness.iter().collect();
                execute_witness(interpreter, &script, &items)
            }
            _ => Err(ScriptError::Rule("WITNESS_PROGRAM_WRONG_LENGTH")),
        }
    } else if version == 1 && program.len() == 32 && !p2sh {
        if flags & flags::TAPROOT == 0 {
            return Ok(());
        }
        let mut items: Vec<_> = witness.iter().collect();
        if items.is_empty() {
            return Err(ScriptError::Rule("WITNESS_PROGRAM_WITNESS_EMPTY"));
        }
        if items.len() >= 2 && items.last().is_some_and(|item| item.first() == Some(&0x50)) {
            interpreter.annex = items.pop();
        }
        if items.len() == 1 {
            let result = interpreter.signing.schnorr(
                interpreter.input,
                items[0],
                program,
                interpreter.annex,
                None,
                interpreter.work,
            )?;
            interpreter.work.require(result)
        } else {
            let control = items
                .pop()
                .ok_or(ScriptError::Rule("TAPROOT_WRONG_CONTROL_SIZE"))?;
            let script = items
                .pop()
                .ok_or(ScriptError::Rule("WITNESS_PROGRAM_WITNESS_EMPTY"))?;
            let leaf = taproot_commitment(program, script, control)?;
            if control[0] & 0xfe != 0xc0 {
                if flags & flags::DISCOURAGE_UPGRADABLE_TAPROOT_VERSION != 0 {
                    return Err(ScriptError::Rule("DISCOURAGE_UPGRADABLE_TAPROOT_VERSION"));
                }
                return Ok(());
            }
            interpreter.version = SigVersion::Tapscript;
            interpreter.leaf = Some(leaf);
            interpreter.budget = witness.size() as i64 + 50;
            execute_witness(interpreter, script, &items)
        }
    } else if !p2sh && version == 1 && program == [0x4e, 0x73] {
        // Pay-to-anchor is the explicitly recognized witness-v1 upgrade hook.
        Ok(())
    } else if flags & flags::DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM != 0 {
        Err(ScriptError::Rule("DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM"))
    } else {
        Ok(())
    }
}

fn execute_witness(
    interpreter: &mut Interpreter<'_, '_, '_>,
    script: &[u8],
    items: &[&[u8]],
) -> Result<()> {
    if interpreter.version == SigVersion::Tapscript {
        // Scan before evaluating anything. OP_SUCCESS overrides oversized
        // stack elements, failing earlier opcodes and malformed trailing bytes.
        let mut pc = 0;
        while pc < script.len() {
            if op_success(instruction(script, &mut pc)?.0) {
                return if interpreter.signing.flags & flags::DISCOURAGE_OP_SUCCESS != 0 {
                    Err(ScriptError::Rule("DISCOURAGE_OP_SUCCESS"))
                } else {
                    Ok(())
                };
            }
        }
        if items.len() > 1000 {
            return Err(ScriptError::Rule("STACK_SIZE"));
        }
    }
    if items.iter().any(|item| item.len() > 520) {
        return Err(ScriptError::Rule("PUSH_SIZE"));
    }
    let mut stack: Vec<_> = items.iter().map(|item| Value::bytes(item)).collect();
    interpreter.execute(script, &mut stack)?;
    if stack.len() != 1 {
        return Err(ScriptError::Rule("CLEANSTACK"));
    }
    interpreter.work.require(pop(&mut stack)?)
}

fn taproot_commitment(program: &[u8], script: &[u8], control: &[u8]) -> Result<TapLeafHash> {
    if control.len() < 33 || control.len() > 33 + 32 * 128 || (control.len() - 33) % 32 != 0 {
        return Err(ScriptError::Rule("TAPROOT_WRONG_CONTROL_SIZE"));
    }
    let mut engine = TapLeafHash::engine();
    engine.input(&[control[0] & 0xfe]);
    Script::from_bytes(script)
        .consensus_encode(&mut engine)
        .map_err(|_| ScriptError::Rule("TAPLEAF_ENCODING"))?;
    let leaf = TapLeafHash::from_engine(engine);
    let mut root = TapNodeHash::from_byte_array(leaf.to_byte_array());
    for sibling in control[33..].chunks_exact(32) {
        let sibling =
            TapNodeHash::from_slice(sibling).map_err(|_| ScriptError::Rule("TAPROOT_CONTROL"))?;
        root = TapNodeHash::from_node_hashes(root, sibling);
    }
    let internal = XOnlyPublicKey::from_slice(&control[1..33])
        .map_err(|_| ScriptError::Rule("TAPROOT_INTERNAL_KEY"))?;
    let output =
        XOnlyPublicKey::from_slice(program).map_err(|_| ScriptError::Rule("TAPROOT_OUTPUT_KEY"))?;
    let tweak = Scalar::from_be_bytes(
        TapTweakHash::from_key_and_tweak(internal, Some(root)).to_byte_array(),
    )
    .map_err(|_| ScriptError::Rule("TAPROOT_TWEAK"))?;
    let parity = if control[0] & 1 == 0 {
        Parity::Even
    } else {
        Parity::Odd
    };
    static SECP: LazyLock<Secp256k1<VerifyOnly>> = LazyLock::new(Secp256k1::verification_only);
    if !internal.tweak_add_check(&SECP, &output, parity, tweak) {
        return Err(ScriptError::Rule("WITNESS_PROGRAM_MISMATCH"));
    }
    Ok(leaf)
}

#[cfg(test)]
mod tests;
