use bitcoin::Script;
use bitcoin::Transaction;
use bitcoin::TxOut;
use bitcoin::hashes::Hash;
use bitcoin::hashes::HashEngine;
use bitcoin::hashes::sha256;
use bitcoin::secp256k1::PublicKey;
use bitcoin::secp256k1::ecdsa;
use bitcoin::sighash::Annex;
use bitcoin::sighash::EcdsaSighashType;
use bitcoin::sighash::Prevouts;
use bitcoin::sighash::SighashCache;
use bitcoin::sighash::TapSighashType;
use bitcoin::taproot::TapLeafHash;
use floresta_sigverify::SignatureCheck;

use crate::Result;
use crate::ScriptError;
use crate::deferred::Candidate;
use crate::deferred::Value;
use crate::deferred::Work;
use crate::flags;
use crate::script::SigVersion;
use crate::script::instruction;

pub(crate) struct Signing<'a> {
    pub(crate) tx: &'a Transaction,
    pub(crate) prevouts: &'a [&'a TxOut],
    pub(crate) flags: u32,
    cache: SighashCache<&'a Transaction>,
}

pub(crate) type PreparedSignature = std::result::Result<Option<([u8; 32], [u8; 64])>, &'static str>;
pub(crate) type PreparedKey = std::result::Result<Option<[u8; 33]>, &'static str>;

impl<'a> Signing<'a> {
    pub(crate) fn new(tx: &'a Transaction, prevouts: &'a [&'a TxOut], flags: u32) -> Self {
        Signing {
            tx,
            prevouts,
            flags,
            cache: SighashCache::new(tx),
        }
    }

    pub(crate) fn prepare_key(&self, key: &[u8], version: SigVersion) -> PreparedKey {
        let compressed = key.len() == 33 && matches!(key[0], 2 | 3);
        let uncompressed = key.len() == 65 && key[0] == 4;
        if self.flags & flags::STRICTENC != 0 && !compressed && !uncompressed {
            return Err("PUBKEYTYPE");
        }
        if version == SigVersion::WitnessV0
            && self.flags & flags::WITNESS_PUBKEYTYPE != 0
            && !compressed
        {
            return Err("WITNESS_PUBKEYTYPE");
        }
        // secp256k1 accepts historical hybrid encodings, as Core does without
        // STRICTENC. Canonicalizing here keeps the native backend ABI narrow.
        Ok(PublicKey::from_slice(key).ok().map(|key| key.serialize()))
    }

    pub(crate) fn prepare_ecdsa(
        &mut self,
        input: usize,
        signature: &[u8],
        script_code: &[u8],
        version: SigVersion,
    ) -> PreparedSignature {
        if signature.is_empty() {
            return Ok(None);
        }
        if self.flags & (flags::DERSIG | flags::LOW_S | flags::STRICTENC) != 0
            && !strict_der(signature)
        {
            return Err("SIG_DER");
        }
        let hash_type = u32::from(signature[signature.len() - 1]);
        if self.flags & flags::STRICTENC != 0 && !(1..=3).contains(&(hash_type & !0x80)) {
            return Err("SIG_HASHTYPE");
        }
        let Ok(mut parsed) = ecdsa::Signature::from_der_lax(&signature[..signature.len() - 1])
        else {
            return Ok(None);
        };
        let original = parsed;
        parsed.normalize_s();
        if self.flags & flags::LOW_S != 0 && parsed != original {
            return Err("SIG_HIGH_S");
        }
        let message = match version {
            SigVersion::Base => {
                // Legacy serialization removes ALL remaining CODESEPARATORs,
                // but not 0xab bytes inside pushed data.
                let mut stripped = Vec::with_capacity(script_code.len());
                let mut pc = 0;
                while pc < script_code.len() {
                    let start = pc;
                    match instruction(script_code, &mut pc) {
                        Ok((opcode, _)) => {
                            if opcode != 0xab {
                                stripped.extend_from_slice(&script_code[start..pc]);
                            }
                        }
                        Err(_) => {
                            // Core's serializer preserves a malformed suffix.
                            stripped.extend_from_slice(&script_code[start..]);
                            break;
                        }
                    }
                }
                self.cache
                    .legacy_signature_hash(input, Script::from_bytes(&stripped), hash_type)
                    .map_err(|_| "SIGHASH_INPUT")?
                    .to_byte_array()
            }
            SigVersion::WitnessV0 => {
                let normalized = EcdsaSighashType::from_consensus(hash_type);
                if normalized.to_u32() == hash_type {
                    self.cache
                        .p2wsh_signature_hash(
                            input,
                            Script::from_bytes(script_code),
                            self.prevouts[input].value,
                            normalized,
                        )
                        .map_err(|_| "SIGHASH_INPUT")?
                        .to_byte_array()
                } else {
                    // rust-bitcoin's typed BIP143 API normalizes unknown hash
                    // types. Their raw four-byte value must still be committed.
                    let mut writer = ReplaceSuffix::new();
                    self.cache
                        .segwit_v0_encode_signing_data_to(
                            &mut writer,
                            input,
                            Script::from_bytes(script_code),
                            self.prevouts[input].value,
                            normalized,
                        )
                        .map_err(|_| "SIGHASH_INPUT")?;
                    writer.finish(hash_type)
                }
            }
            SigVersion::Tapscript => return Err("SIG_VERSION"),
        };
        Ok(Some((message, parsed.serialize_compact())))
    }

    pub(crate) fn candidate(
        signature: PreparedSignature,
        key: PreparedKey,
        work: &mut Work<'_>,
    ) -> Candidate {
        let signature = match signature {
            Ok(signature) => signature,
            Err(error) => return Candidate::EncodingError(error),
        };
        let key = match key {
            Ok(key) => key,
            Err(error) => return Candidate::EncodingError(error),
        };
        match (signature, key) {
            (Some((message, signature)), Some(public_key)) => {
                let Value::Deferred(id) = work.check(SignatureCheck::Ecdsa {
                    message,
                    signature,
                    public_key,
                }) else {
                    unreachable!("signature jobs always have an identity")
                };
                Candidate::Check(id)
            }
            _ => Candidate::Constant(false),
        }
    }

    pub(crate) fn schnorr(
        &mut self,
        input: usize,
        signature: &[u8],
        key: &[u8],
        annex: Option<&[u8]>,
        leaf: Option<(TapLeafHash, u32)>,
        work: &mut Work<'_>,
    ) -> Result<Value> {
        let hash_type = match signature.len() {
            64 => TapSighashType::Default,
            65 if signature[64] != 0 => TapSighashType::from_consensus_u8(signature[64])
                .map_err(|_| ScriptError::Rule("SCHNORR_SIG_HASHTYPE"))?,
            65 => return Err(ScriptError::Rule("SCHNORR_SIG_HASHTYPE")),
            _ => return Err(ScriptError::Rule("SCHNORR_SIG_SIZE")),
        };
        let annex = annex
            .map(Annex::new)
            .transpose()
            .map_err(|_| ScriptError::Rule("ANNEX"))?;
        let message = self
            .cache
            .taproot_signature_hash(input, &Prevouts::All(self.prevouts), annex, leaf, hash_type)
            .map_err(|_| ScriptError::Rule("SCHNORR_SIGHASH"))?
            .to_byte_array();
        let public_key = key
            .try_into()
            .map_err(|_| ScriptError::Rule("SCHNORR_PUBKEY"))?;
        let signature = signature[..64]
            .try_into()
            .map_err(|_| ScriptError::Rule("SCHNORR_SIG_SIZE"))?;
        Ok(work.check(SignatureCheck::Schnorr {
            message,
            signature,
            public_key,
        }))
    }
}

fn strict_der(sig: &[u8]) -> bool {
    if !(9..=73).contains(&sig.len()) || sig[0] != 0x30 || usize::from(sig[1]) != sig.len() - 3 {
        return false;
    }
    let r = usize::from(sig[3]);
    if 5 + r >= sig.len() {
        return false;
    }
    let s = usize::from(sig[5 + r]);
    r + s + 7 == sig.len()
        && sig[2] == 2
        && r != 0
        && sig[4] & 0x80 == 0
        && !(r > 1 && sig[4] == 0 && sig[5] & 0x80 == 0)
        && sig[r + 4] == 2
        && s != 0
        && sig[r + 6] & 0x80 == 0
        && !(s > 1 && sig[r + 6] == 0 && sig[r + 7] & 0x80 == 0)
}

/// Hashes a stream while retaining its last four bytes, allowing the typed
/// sighash encoder's normalized flag to be replaced without a preimage buffer.
struct ReplaceSuffix {
    engine: sha256::HashEngine,
    suffix: [u8; 4],
    length: usize,
}

impl ReplaceSuffix {
    fn new() -> Self {
        Self {
            engine: sha256::Hash::engine(),
            suffix: [0; 4],
            length: 0,
        }
    }

    fn finish(mut self, hash_type: u32) -> [u8; 32] {
        self.engine.input(&hash_type.to_le_bytes());
        sha256::Hash::hash(sha256::Hash::from_engine(self.engine).as_byte_array()).to_byte_array()
    }
}

impl bitcoin::io::Write for ReplaceSuffix {
    fn write(&mut self, bytes: &[u8]) -> bitcoin::io::Result<usize> {
        if bytes.len() >= 4 {
            self.engine.input(&self.suffix[..self.length]);
            self.engine.input(&bytes[..bytes.len() - 4]);
            self.suffix.copy_from_slice(&bytes[bytes.len() - 4..]);
            self.length = 4;
        } else {
            for byte in bytes {
                if self.length == 4 {
                    self.engine.input(&self.suffix[..1]);
                    self.suffix.copy_within(1..4, 0);
                    self.length -= 1;
                }
                self.suffix[self.length] = *byte;
                self.length += 1;
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> bitcoin::io::Result<()> {
        Ok(())
    }
}
