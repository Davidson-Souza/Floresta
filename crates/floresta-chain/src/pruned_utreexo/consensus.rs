// SPDX-License-Identifier: MIT OR Apache-2.0

//! A collection of functions that implement the consensus rules for the Bitcoin Network.
//! This module contains functions that are used to verify blocks and transactions, and doesn't
//! assume anything about the chainstate, so it can be used in any context.
//! We use this to avoid code reuse among the different implementations of the chainstate.

extern crate alloc;
#[cfg(feature = "experimental-script")]
extern crate std;

use bitcoin::Amount;
use bitcoin::Block;
use bitcoin::CompactTarget;
use bitcoin::Network;
use bitcoin::OutPoint;
use bitcoin::ScriptBuf;
use bitcoin::Target;
use bitcoin::Transaction;
use bitcoin::TxIn;
use bitcoin::Txid;
use bitcoin::absolute;
use bitcoin::block::Header as BlockHeader;
#[cfg(feature = "bitcoinkernel")]
use bitcoin::consensus::serialize;
use bitcoin::constants::MAX_BLOCK_SIGOPS_COST;
use bitcoin::hashes::Hash;
use bitcoin::hashes::sha256;
use bitcoin::locktime::relative;
use bitcoin::params::Params;
use bitcoin::script;
#[cfg(feature = "bitcoinkernel")]
use bitcoinkernel::PrecomputedTransactionData;
#[cfg(feature = "bitcoinkernel")]
use bitcoinkernel::ScriptVerificationFlags;
use floresta_common::prelude::*;
use rustreexo::node_hash::BitcoinNodeHash;
use rustreexo::proof::Proof;
use rustreexo::stump::Stump;
use swift_sync_agg::SwiftSyncAgg;

use super::chainparams::ChainParams;
use super::error::BlockValidationErrors;
use super::error::BlockchainError;
use super::sigops::SigopExt;
use super::udata;
use crate::TransactionError;
use crate::extensions::Bip30UnspendableExt;
use crate::extensions::BlockExt;
use crate::extensions::TransactionExt;
use crate::pruned_utreexo::utxo_data::UtxoData;
use crate::swift_sync_agg::SipHashKeys;
use crate::swift_sync_agg::TxidHashMidstate;

#[cfg(feature = "experimental-script")]
static EXPERIMENTAL_SCRIPT: std::sync::OnceLock<Option<floresta_sigverify::BatchVerifier>> =
    std::sync::OnceLock::new();

/// Selects the process-wide script validator before starting any chain workers.
///
/// This experimental choice is immutable: multiple nodes in one process must agree.
/// Without explicit initialization, validation continues to use libbitcoinkernel.
#[cfg(feature = "experimental-script")]
pub fn configure_experimental_script_validation(enabled: bool) -> Result<(), String> {
    if let Some(current) = EXPERIMENTAL_SCRIPT.get() {
        return if current.is_some() == enabled {
            Ok(())
        } else {
            Err("script validator already configured differently in this process".into())
        };
    }
    let verifier = if enabled {
        Some(floresta_sigverify::BatchVerifier::new().map_err(|err| err.to_string())?)
    } else {
        None
    };
    if EXPERIMENTAL_SCRIPT.set(verifier).is_err() {
        return configure_experimental_script_validation(enabled);
    }
    Ok(())
}

/// Returns the process-wide verifier only when experimental validation was opted into.
#[cfg(feature = "experimental-script")]
pub fn experimental_script_verifier() -> Option<&'static floresta_sigverify::BatchVerifier> {
    EXPERIMENTAL_SCRIPT.get().and_then(Option::as_ref)
}

/// Maximum halving count before the subsidy shift exceeds a `u64`.
const MAX_SUBSIDY_HALVINGS: u32 = u64::BITS;

/// Maximum script length in bytes, as defined [in Bitcoin Core](https://github.com/bitcoin/bitcoin/blob/v30.0/src/script/script.h#L40).
const MAX_SCRIPT_SIZE: usize = 10_000;

/// The version tag to be prepended to the leafhash. It's just the sha512 hash of the string
/// `UtreexoV1` represented as a vector of [u8] ([85 116 114 101 101 120 111 86 49]).
/// The same tag is "5574726565786f5631" as a hex string.
pub const UTREEXO_TAG_V1: [u8; 64] = [
    0x5b, 0x83, 0x2d, 0xb8, 0xca, 0x26, 0xc2, 0x5b, 0xe1, 0xc5, 0x42, 0xd6, 0xcc, 0xed, 0xdd, 0xa8,
    0xc1, 0x45, 0x61, 0x5c, 0xff, 0x5c, 0x35, 0x72, 0x7f, 0xb3, 0x46, 0x26, 0x10, 0x80, 0x7e, 0x20,
    0xae, 0x53, 0x4d, 0xc3, 0xf6, 0x42, 0x99, 0x19, 0x99, 0x31, 0x77, 0x2e, 0x03, 0x78, 0x7d, 0x18,
    0x15, 0x6e, 0xb3, 0x15, 0x1e, 0x0e, 0xd1, 0xb3, 0x09, 0x8b, 0xdc, 0x84, 0x45, 0x86, 0x18, 0x85,
];

/// The unspendable UTXO on block 91_722 that exists because of the historical
/// [BIP30 violation](https://bips.dev/30/). For Utreexo, this UTXO is not overwritten
/// as we commit the block hash in the leafhash. But since non-Utreexo nodes consider
/// this as unspendable as it's already been overwritten, we also need to make it not spendable.
///
/// Encoded in hex string is 84b3af0783b410b4564c5d1f361868559f7cf77cfc65ce2be951210357022fe3.
pub const UNSPENDABLE_BIP30_UTXO_91722: [u8; 32] = [
    0x84, 0xb3, 0xaf, 0x07, 0x83, 0xb4, 0x10, 0xb4, 0x56, 0x4c, 0x5d, 0x1f, 0x36, 0x18, 0x68, 0x55,
    0x9f, 0x7c, 0xf7, 0x7c, 0xfc, 0x65, 0xce, 0x2b, 0xe9, 0x51, 0x21, 0x03, 0x57, 0x02, 0x2f, 0xe3,
];

/// The unspendable UTXO on block 91_812 that exists because of the historical
/// [BIP30 violation](https://bips.dev/30/). For Utreexo, this UTXO is not overwritten
/// as we commit the block hash in the leafhash. But since non-Utreexo nodes consider
/// this as unspendable as it's already been overwritten, we also need to make it not spendable.
///
/// Encoded in hex string is bc6b4bf7cebbd33a18d6b0fe1f8ecc7aa5403083c39ee343b985d51fd0295ad8.
pub const UNSPENDABLE_BIP30_UTXO_91812: [u8; 32] = [
    0xbc, 0x6b, 0x4b, 0xf7, 0xce, 0xbb, 0xd3, 0x3a, 0x18, 0xd6, 0xb0, 0xfe, 0x1f, 0x8e, 0xcc, 0x7a,
    0xa5, 0x40, 0x30, 0x83, 0xc3, 0x9e, 0xe3, 0x43, 0xb9, 0x85, 0xd5, 0x1f, 0xd0, 0x29, 0x5a, 0xd8,
];

#[derive(Debug)]
/// Aggregator delta, supply contribution and Utreexo addition leaf hashes returned by
/// [`Consensus::process_block_swiftsync`] or [`Consensus::process_block_swiftsync_full`].
///
/// `unspent_amount` includes both hinted unspent outputs and unspendable outputs.
pub struct SwiftSyncDelta {
    pub aggregator_delta: SwiftSyncAgg,
    pub unspent_amount: Amount,
    pub utreexo_adds: Vec<BitcoinNodeHash>,
}

/// A locally checked SwiftSync block whose deferred signature checks are not yet complete.
///
/// The delta must not be committed until every pending verification succeeds.
#[cfg(feature = "experimental-script")]
#[derive(Debug)]
pub struct PreparedSwiftSyncBlock {
    delta: SwiftSyncDelta,
    scripts: Vec<(Txid, floresta_script::PendingScriptVerification)>,
}

#[cfg(feature = "experimental-script")]
impl PreparedSwiftSyncBlock {
    /// Transfers the delta and transaction-tagged signature work to the coordinator.
    pub fn into_parts(
        self,
    ) -> (
        SwiftSyncDelta,
        Vec<(Txid, floresta_script::PendingScriptVerification)>,
    ) {
        (self.delta, self.scripts)
    }
}

/// Nonblocking admission to an asynchronous signature coordinator.
#[cfg(feature = "experimental-script")]
pub trait SwiftSyncVerifier: core::fmt::Debug + Send + Sync {
    /// Reserves capacity before script preparation, or returns `None` when full or closed.
    /// This must not block on queue capacity or cryptographic verification.
    fn try_reserve(&self) -> Option<Box<dyn SwiftSyncVerificationSlot>>;
}

/// An owned coordinator reservation. Dropping an unused slot releases its capacity.
#[cfg(feature = "experimental-script")]
pub trait SwiftSyncVerificationSlot: Send {
    /// Enqueues work without blocking or executing cryptographic checks on the caller.
    /// Capacity is guaranteed by the reservation. The callback must run exactly once,
    /// after all checks finish or fail, including if the coordinator shuts down.
    fn submit(
        self: Box<Self>,
        block: PreparedSwiftSyncBlock,
        completion: Box<dyn FnOnce(Result<SwiftSyncDelta, BlockchainError>) + Send>,
    );
}

/// This struct contains all the information and methods needed to validate a block,
/// it is used by the [ChainState](crate::ChainState) to validate blocks and transactions.
#[derive(Debug, Clone)]
pub struct Consensus {
    /// The parameters of the chain we are validating, it is usually hardcoded
    /// constants. See [ChainParams] for more information.
    pub parameters: ChainParams,
}

impl From<Network> for Consensus {
    fn from(network: Network) -> Self {
        Self {
            parameters: network.into(),
        }
    }
}

/// The lock-time cutoff for a candidate block: before CSV/BIP113 activation this is the
/// block's own header time, and after activation it is the previous block's Median Time
/// Past (MTP). Used to check both BIP113 (absolute lock-time) and BIP68 (relative
/// lock-time) transaction finality.
///
/// BIP68 only applies once CSV has activated: Bitcoin Core only enforces relative
/// lock-times once CSV is active, since before that `nSequence` had different
/// (RBF-signaling) semantics. The `Mtp` variant implies BIP68 is enforced; `HeaderTime`
/// implies it isn't.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockTimeCutoff {
    /// Pre-CSV-activation: the candidate block's own header time.
    HeaderTime(u32),

    /// Post-CSV-activation: the previous block's Median Time Past.
    Mtp(u32),
}

impl LockTimeCutoff {
    /// Returns the cutoff value, regardless of variant. Used for the BIP113 check, which
    /// applies at every height, just against a different cutoff before/after activation.
    fn value(self) -> u32 {
        match self {
            Self::HeaderTime(value) | Self::Mtp(value) => value,
        }
    }

    /// Returns whether a BIP68 relative `lock` is satisfied, given the number of blocks
    /// elapsed since the spent UTXO's creation height and the UTXO's creation time.
    ///
    /// Always satisfied before CSV activation, since BIP68 isn't enforced yet.
    fn relative_locktime_satisfied(
        self,
        lock: relative::LockTime,
        elapsed_height: u32,
        creation_time: u32,
    ) -> bool {
        let Self::Mtp(value) = self else {
            return true;
        };

        // The lock value is at most 16 bits, so comparing in `u32` never truncates `elapsed_*`.
        match lock {
            relative::LockTime::Blocks(blocks) => elapsed_height >= u32::from(blocks.value()),
            relative::LockTime::Time(time) => {
                let elapsed_intervals = value.saturating_sub(creation_time) / 512;
                elapsed_intervals >= u32::from(time.value())
            }
        }
    }
}

impl Consensus {
    /// Returns the block-finality lock-time cutoff for a candidate block.
    ///
    /// Before CSV/BIP113 activation this is the block header time. After activation
    /// it is the previous block's Median Time Past (MTP).
    pub fn block_lock_time_cutoff<E>(
        &self,
        height: u32,
        header: &BlockHeader,
        previous_median_time_past: impl FnOnce() -> Result<u32, E>,
    ) -> Result<LockTimeCutoff, E> {
        if height >= self.parameters.csv_activation_height {
            previous_median_time_past().map(LockTimeCutoff::Mtp)
        } else {
            Ok(LockTimeCutoff::HeaderTime(header.time))
        }
    }

    /// Returns the amount of block subsidy to be paid in a block, given its height.
    ///
    /// The Bitcoin Core source can be found [here](https://github.com/bitcoin/bitcoin/blob/2b211b41e36f914b8d0487e698b619039cc3c8e2/src/validation.cpp#L1501-L1512).
    pub fn get_subsidy(&self, height: u32) -> Amount {
        let halvings = height / self.parameters.subsidy_halving_interval.get();
        // Force block reward to zero when right shift is undefined.
        if halvings >= MAX_SUBSIDY_HALVINGS {
            return Amount::ZERO;
        }

        let mut subsidy = 50 * Amount::ONE_BTC.to_sat();
        // Subsidy is cut in half every 210,000 blocks which will occur approximately every 4 years.
        subsidy >>= halvings;
        Amount::from_sat(subsidy)
    }

    /// Maximum theoretical supply at the given height. Excludes the unspendable genesis subsidy.
    ///
    /// # Panics
    ///
    /// Panics if `height` is `u32::MAX`.
    pub fn max_supply_at_height(&self, height: u32) -> Amount {
        let blocks_per_epoch = self.parameters.subsidy_halving_interval.get();

        // Block count includes the genesis block
        let block_count = height.checked_add(1).expect("height must be < u32::MAX");

        // Full epochs completely included + remainder blocks in the next epoch
        let full_epochs = block_count / blocks_per_epoch;
        let rem_blocks = block_count % blocks_per_epoch;

        let epoch_subsidy = |epoch: u32| self.get_subsidy(blocks_per_epoch * epoch).to_sat();

        let mut total: u64 = 0;

        // Sum full epochs before the subsidy shift limit
        for epoch in 0..full_epochs.min(MAX_SUBSIDY_HALVINGS) {
            total += u64::from(blocks_per_epoch) * epoch_subsidy(epoch);
        }

        // Add remainder in the current epoch, if before the subsidy shift limit
        if full_epochs < MAX_SUBSIDY_HALVINGS {
            total += u64::from(rem_blocks) * epoch_subsidy(full_epochs);
        }

        // Exclude the unspendable genesis subsidy, which was included above
        total -= epoch_subsidy(0);

        Amount::from_sat(total)
    }

    /// A script is unspendable if its length is larger than 10,000 bytes or if it starts with an
    /// `OP_RETURN`. This follows the
    /// [Bitcoin Core implementation](https://github.com/bitcoin/bitcoin/blob/v30.0/src/script/script.h#L571).
    pub fn is_unspendable(script: &ScriptBuf) -> bool {
        script.len() > MAX_SCRIPT_SIZE || script.is_op_return()
    }

    /// Verify if all transactions in a block are valid. Here we check the following:
    /// - The block must contain at least one transaction, and this transaction must be coinbase
    /// - The first transaction in the block must be coinbase
    /// - The coinbase transaction must have the correct value (subsidy + fees)
    /// - The block must not create more coins than allowed
    /// - The block's signature-operation cost must not exceed the consensus limit
    /// - No output may be spent more than once within the block
    /// - All transactions must be valid, as verified by [`Consensus::verify_transaction`]
    ///
    /// `utxos` must contain only outputs supplied by the Utreexo proof. Outputs created by this
    /// block are inserted after their transaction validates, preserving consensus transaction
    /// order for same-block spends.
    #[allow(unused)]
    pub fn verify_block_transactions(
        height: u32,
        lock_time_cutoff: LockTimeCutoff,
        utxos: HashMap<OutPoint, UtxoData>,
        transactions: &[Transaction],
        subsidy: Amount,
        verify_script: bool,
        flags: u32,
    ) -> Result<(), BlockchainError> {
        Self::verify_block_transactions_with(
            height,
            lock_time_cutoff,
            utxos,
            transactions,
            subsidy,
            flags,
            &mut |transaction, spent_utxos, flags| {
                Self::verify_scripts_if_enabled(transaction, spent_utxos, verify_script, flags)
            },
        )
    }

    fn verify_block_transactions_with(
        height: u32,
        lock_time_cutoff: LockTimeCutoff,
        mut utxos: HashMap<OutPoint, UtxoData>,
        transactions: &[Transaction],
        subsidy: Amount,
        flags: u32,
        scripts: &mut impl FnMut(&Transaction, &[UtxoData], u32) -> Result<(), BlockchainError>,
    ) -> Result<(), BlockchainError> {
        // Blocks must contain at least one transaction (i.e., the coinbase)
        if transactions.is_empty() {
            Err(BlockValidationErrors::EmptyBlock)?;
        }

        // Total block fees that the miner can claim in the coinbase
        let mut fee = Amount::ZERO;
        let mut sigop_cost: usize = 0;

        for (n, transaction) in transactions.iter().enumerate() {
            if !Self::is_final_transaction(transaction, height, lock_time_cutoff) {
                Err(BlockValidationErrors::NonFinalTransaction)?;
            }

            // Match Bitcoin Core's ConnectBlock: accumulate GetTransactionSigOpCost before
            // spending the inputs, including the coinbase transaction's legacy sigops.
            // https://github.com/bitcoin/bitcoin/blob/v31.0/src/validation.cpp#L2519-L2569
            sigop_cost = sigop_cost.saturating_add(transaction.sigop_cost(&utxos, flags));
            if sigop_cost > usize::try_from(MAX_BLOCK_SIGOPS_COST).expect("non-negative") {
                Err(BlockValidationErrors::TooManySigops)?;
            }

            if n == 0 {
                if !transaction.is_coinbase() {
                    Err(BlockValidationErrors::FirstTxIsNotCoinbase)?;
                }
                Self::verify_coinbase(transaction)?;
            } else {
                // Actually verify the transaction
                let (in_value, out_value) = Self::verify_transaction_with(
                    transaction,
                    &mut utxos,
                    height,
                    lock_time_cutoff,
                    flags,
                    scripts,
                )?;

                // Fee is the difference between inputs and outputs. In the above function call we
                // have verified that `out_value <= in_value` (no underflow risk).
                fee = fee
                    .checked_add(in_value - out_value)
                    .ok_or(BlockValidationErrors::TooManyCoins)?;
            }

            // Outputs become spendable only after their creating transaction has been validated.
            // In particular, this rejects transactions that spend an output created later in the
            // same block.
            let txid = transaction.compute_txid();
            for (vout, txout) in transaction.output.iter().enumerate() {
                utxos.insert(
                    OutPoint::new(txid, vout as u32),
                    UtxoData {
                        txout: txout.clone(),
                        is_coinbase: n == 0,
                        creation_height: height,
                        creation_time: lock_time_cutoff.value(),
                    },
                );
            }
        }

        // Check coinbase output values to ensure the miner isn't producing excess coins
        let allowed_reward = fee
            .checked_add(subsidy)
            .ok_or(BlockValidationErrors::TooManyCoins)?;

        let coinbase_total = Self::total_out_value(&transactions[0])?;

        if coinbase_total > allowed_reward {
            Err(BlockValidationErrors::BadCoinbaseOutValue)?;
        }

        Ok(())
    }

    /// Performs all transaction checks that are independent of the spent outputs and produces
    /// a [`SwiftSyncAgg`] given the `unspent_indexes` hints and a secret `salt`. This is the
    /// AssumeValid SwiftSync version of [`Consensus::verify_block_transactions`].
    ///
    /// This function calls [`Consensus::check_transaction_context_free`] since previous outputs
    /// are not available (we assume the unlocking script is valid). Then, it removes all input
    /// `OutPoint`s from the aggregator and adds all hinted-as-spent outputs to it.
    ///
    /// Returns the resulting aggregator and the total unspent amount that has been locked in
    /// this block.
    fn verify_block_transactions_swiftsync(
        height: u32,
        block: &Block,
        txids: Vec<Txid>,
        unspent_indexes: &HashSet<u32>,
        salt: &SipHashKeys,
    ) -> Result<(SwiftSyncAgg, Amount), BlockchainError> {
        let transactions = &block.txdata;
        assert_eq!(transactions.len(), txids.len());

        // Blocks must contain at least one transaction (i.e., the coinbase)
        if transactions.is_empty() {
            Err(BlockValidationErrors::EmptyBlock)?;
        }

        // The block-wide output index to compare against unspent output hints
        let mut output_index = 0;
        // Bad hints can overcount outputs in a valid block. Saturate and let final checks abort
        // SwiftSync instead of returning `TooManyCoins`, which would wrongly invalidate the block.
        let mut unspent_amount = Amount::ZERO;
        let mut agg = SwiftSyncAgg::zero();

        for (n, (transaction, txid)) in transactions.iter().zip(txids).enumerate() {
            if n == 0 {
                if !transaction.is_coinbase() {
                    Err(BlockValidationErrors::FirstTxIsNotCoinbase)?;
                }
                Self::verify_coinbase(transaction)?;
                let coinbase_total = Self::total_out_value(transaction)?;

                // We don't know how much money is paid in fees (it would require input amounts),
                // so we can't check the exact amount here
                if coinbase_total > Amount::MAX_MONEY {
                    Err(BlockValidationErrors::TooManyCoins)?;
                }

                // Skip BIP-30 unspendable coinbase outputs
                if block.is_bip30_unspendable(height) {
                    continue;
                }
            } else {
                // Verify the non-coinbase transaction and remove the inputs from the aggregator
                Self::check_transaction_context_free(transaction)?;

                for input in transaction.input.iter() {
                    agg.remove(salt, &input.previous_output);
                }
            }

            let mut spent_vouts = Vec::new();
            for (vout, out) in transaction.output.iter().enumerate() {
                // Special case: unspendable outputs do not count for the block `output_index`
                if Self::is_unspendable(&out.script_pubkey) {
                    unspent_amount = unspent_amount.checked_add(out.value).unwrap_or(Amount::MAX);
                    continue;
                }

                // According to the hints, is this output unspent? If not, add it to the aggregator
                let hinted_unspent = unspent_indexes.contains(&output_index);

                if hinted_unspent {
                    unspent_amount = unspent_amount.checked_add(out.value).unwrap_or(Amount::MAX);
                } else {
                    spent_vouts.push(vout as u32);
                }
                output_index += 1;
            }
            // Only add spent outputs to the aggregator
            Self::add_outputs_to_agg(salt, &mut agg, txid, spent_vouts);
        }

        Ok((agg, unspent_amount))
    }

    /// Helper to compute the outputs `OutPoint` hashes efficiently and add them to the aggregator.
    ///
    /// Returns immediately if `spent_vouts` is empty. Otherwise, adds the corresponding
    /// `txid:vout` outpoints. For multiple `vout`s, it computes the `txid` hash midstate once and
    /// reuses it for each `vout`.
    fn add_outputs_to_agg(
        salt: &SipHashKeys,
        agg: &mut SwiftSyncAgg,
        txid: Txid,
        spent_vouts: Vec<u32>,
    ) {
        match spent_vouts.len() {
            // Nothing needs to be added to the aggregator
            0 => {}

            // Only one `OutPoint` to add
            1 => agg.add(salt, &OutPoint::new(txid, spent_vouts[0])),

            // All `OutPoints` to hash here will share the same txid, only differing in the vout.
            // Thus, we can compute the midstate once, amortizing this cost for all `OutPoints`,
            // which is around 57% less work given enough spent outputs.
            _ => {
                let midstate = TxidHashMidstate::new(salt, txid.as_byte_array());
                for vout in spent_vouts {
                    agg.add_with_vout(midstate.clone(), vout);
                }
            }
        }
    }

    /// Returns the total sum of money in the outputs of the given transaction.
    fn total_out_value(transaction: &Transaction) -> Result<Amount, BlockchainError> {
        let mut value = Amount::ZERO;
        for out in &transaction.output {
            value = value
                .checked_add(out.value)
                .ok_or(BlockValidationErrors::TooManyCoins)?;
        }

        Ok(value)
    }

    /// Verifies a single, non-coinbase transaction. To verify (the structure of) a coinbase
    /// transaction, use [`Consensus::verify_coinbase`].
    ///
    /// This function checks that the transaction:
    ///   - Has at least one input and one output
    ///   - Doesn't have null PrevOuts (reserved only for coinbase transactions)
    ///   - Doesn't spend more coins than it claims in the inputs
    ///   - Doesn't "move" more coins than allowed (at most 21 million)
    ///   - Spends mature coins, in case any input refers to a coinbase transaction
    ///   - Has valid scripts (if we don't assume them), and within the allowed size
    ///
    /// Inputs are removed from `utxos` as they are loaded, independently of script validation.
    /// This makes them unavailable to later transactions in the same block. Callers should treat
    /// `utxos` as scratch validation state and discard it if this function returns an error.
    pub fn verify_transaction(
        transaction: &Transaction,
        utxos: &mut HashMap<OutPoint, UtxoData>,
        height: u32,
        lock_time_cutoff: LockTimeCutoff,
        _verify_script: bool,
        _flags: u32,
    ) -> Result<(Amount, Amount), BlockchainError> {
        Self::verify_transaction_with(
            transaction,
            utxos,
            height,
            lock_time_cutoff,
            _flags,
            &mut |transaction, spent_utxos, flags| {
                Self::verify_scripts_if_enabled(transaction, spent_utxos, _verify_script, flags)
            },
        )
    }

    fn verify_transaction_with(
        transaction: &Transaction,
        utxos: &mut HashMap<OutPoint, UtxoData>,
        height: u32,
        lock_time_cutoff: LockTimeCutoff,
        flags: u32,
        scripts: &mut impl FnMut(&Transaction, &[UtxoData], u32) -> Result<(), BlockchainError>,
    ) -> Result<(Amount, Amount), BlockchainError> {
        let txid = || transaction.compute_txid();

        let out_value = Self::check_transaction_context_free(transaction)?;

        // Take ownership of the inputs so later transactions cannot spend them again.
        // This vector keeps the UTXOs in tx-input order, as required by bitcoinkernel.
        let mut spent_utxos = Vec::with_capacity(transaction.input.len());

        let mut in_value = Amount::ZERO;
        for input in &transaction.input {
            let utxo = Self::take_utxo(input, utxos, txid)?;
            let txout = &utxo.txout;

            // A coinbase output created at height n can only be spent at height >= n + 100
            if utxo.is_coinbase && (height < utxo.creation_height + 100) {
                Err(tx_err!(txid, CoinbaseNotMatured))?;
            }

            // BIP68: relative lock-time only applies to version >= 2 transactions, and only
            // to inputs whose sequence number doesn't have the disable flag set.
            if transaction.is_bip68_enabled() {
                if let Some(lock) = input.sequence.to_relative_lock_time() {
                    let elapsed_height = height.saturating_sub(utxo.creation_height);

                    let satisfied = lock_time_cutoff.relative_locktime_satisfied(
                        lock,
                        elapsed_height,
                        utxo.creation_time,
                    );

                    if !satisfied {
                        Err(tx_err!(txid, BadRelativeLockTime))?;
                    }
                }
            }

            // Check script sizes (spent txo pubkey, inputs are covered already)
            Self::validate_script_size(&txout.script_pubkey, txid)?;

            in_value = in_value
                .checked_add(txout.value)
                .ok_or(BlockValidationErrors::TooManyCoins)?;

            spent_utxos.push(utxo);
        }

        // Sanity check
        if in_value > Amount::MAX_MONEY {
            Err(BlockValidationErrors::TooManyCoins)?;
        }

        // Value in should be greater or equal to value out. Otherwise, inflation.
        if out_value > in_value {
            Err(tx_err!(txid, NotEnoughMoney))?;
        }

        scripts(transaction, &spent_utxos, flags)?;

        Ok((in_value, out_value))
    }

    fn verify_scripts_if_enabled(
        _transaction: &Transaction,
        _spent_utxos: &[UtxoData],
        _verify_script: bool,
        _flags: u32,
    ) -> Result<(), BlockchainError> {
        #[cfg(feature = "bitcoinkernel")]
        if _verify_script {
            Self::verify_input_scripts(_transaction, _spent_utxos, _flags)?;
        }
        Ok(())
    }

    #[cfg(feature = "bitcoinkernel")]
    /// Verifies each input script against the transaction-local UTXOs, in input order.
    fn verify_input_scripts(
        transaction: &Transaction,
        spent_utxos: &[UtxoData],
        flags: ScriptVerificationFlags,
    ) -> Result<(), BlockchainError> {
        #[cfg(feature = "experimental-script")]
        if let Some(verifier) = experimental_script_verifier() {
            let prevouts = spent_utxos
                .iter()
                .map(|utxo| &utxo.txout)
                .collect::<Vec<_>>();
            floresta_script::verify_transaction(transaction, &prevouts, flags, verifier).map_err(
                |err| {
                    tx_err!(
                        || transaction.compute_txid(),
                        ScriptValidationError,
                        err.to_string()
                    )
                },
            )?;
            return Ok(());
        }

        let tx = serialize(&transaction);
        let txid = || transaction.compute_txid();

        let tx = bitcoinkernel::Transaction::try_from(tx.as_slice())
            .map_err(|e| tx_err!(txid, ScriptValidationError, e.to_string()))?;

        let mut prevouts = Vec::with_capacity(spent_utxos.len());
        let mut prevout_data = Vec::with_capacity(spent_utxos.len());

        for utxo in spent_utxos {
            let txout = &utxo.txout;

            let value =
                i64::try_from(txout.value.to_sat()).map_err(|_| tx_err!(txid, TooManyCoins))?;
            let spk = bitcoinkernel::ScriptPubkey::try_from(txout.script_pubkey.as_bytes())
                .map_err(|e| tx_err!(txid, ScriptValidationError, e.to_string()))?;

            prevouts.push(bitcoinkernel::TxOut::new(&spk, value));
            prevout_data.push((spk, value));
        }

        let tx_data = PrecomputedTransactionData::new(&tx, &prevouts)
            .map_err(|e| tx_err!(txid, ScriptValidationError, e.to_string()))?;

        for (input_index, (script, amount)) in prevout_data.iter().enumerate() {
            bitcoinkernel::verify(
                script,
                Some(*amount),
                &tx,
                input_index,
                Some(flags),
                &tx_data,
            )
            .map_err(|e| tx_err!(txid, ScriptValidationError, e.to_string()))?;
        }

        Ok(())
    }

    /// Returns `true` if the transaction contains duplicate inputs
    /// (the same `OutPoint` is spent more than once).
    ///
    /// Optimized for the most common cases: over 80% of Bitcoin transactions
    /// have a single input (see <https://mainnet.observer/charts/transactions-1in/>),
    /// which is handled with no allocation. Two-input transactions are handled
    /// with a single equality check. Only transactions with three or more inputs
    /// fall back to a `HashSet`.
    fn has_duplicate_inputs(inputs: &[TxIn]) -> bool {
        match inputs.len() {
            1 => false,
            2 => inputs[0].previous_output == inputs[1].previous_output,
            _ => {
                let mut seen = HashSet::with_capacity(inputs.len());
                for input in inputs {
                    if !seen.insert(&input.previous_output) {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// Performs consensus checks that are independent of the spent outputs (non-coinbase only).
    /// Returns the total output value as an [`Amount`].
    pub fn check_transaction_context_free(
        transaction: &Transaction,
    ) -> Result<Amount, BlockchainError> {
        let txid = || transaction.compute_txid();

        if transaction.input.is_empty() {
            Err(tx_err!(txid, EmptyInputs))?;
        }
        if transaction.output.is_empty() {
            Err(tx_err!(txid, EmptyOutputs))?;
        }

        for input in &transaction.input {
            // Null PrevOuts are only allowed in coinbase inputs
            if input.previous_output.is_null() {
                Err(tx_err!(txid, NullPrevOut))?;
            }

            // Witness size is intentionally not checked here — witness-specific
            // limits are enforced during script execution, not in context-free checks.
            // This matches Bitcoin Core's CheckTransaction() which explicitly skips
            // witness in context-free checks because witness data has not been
            // checked for malleability at this point.
            // See: https://github.com/bitcoin/bitcoin/blob/master/src/consensus/tx_check.cpp
            Self::validate_script_size(&input.script_sig, txid)?;
        }

        // Check for duplicate inputs (CVE-2018-17144).
        // UpdateCoins does not detect duplicates — a duplicate prevout causes either
        // a crash or an inflation bug depending on the coins database implementation.
        // Bitcoin Core catches this explicitly in CheckTransaction() for the same reason.
        // after:
        if Self::has_duplicate_inputs(&transaction.input) {
            Err(tx_err!(txid, DuplicateInput))?;
        }
        let out_value = Self::total_out_value(transaction)?;

        // Sanity check
        if out_value > Amount::MAX_MONEY {
            Err(BlockValidationErrors::TooManyCoins)?;
        }

        Ok(out_value)
    }

    /// The lowest header version accepted at `height`, as in Core's `ContextualCheckBlockHeader`
    /// (`bad-version`).
    ///
    /// Each of BIP34, BIP66 and BIP65 raises the minimum at its own height, and the heights are
    /// not in order on every network (on regtest BIP34 comes last). Before all three, any version
    /// is accepted, 0 and negative ones included.
    pub fn min_header_version(params: &Params, height: u32) -> i32 {
        [
            (params.bip34_height, 2),
            (params.bip66_height, 3),
            (params.bip65_height, 4),
        ]
        .into_iter()
        .filter(|(activation, _)| height >= *activation)
        .map(|(_, version)| version)
        .max()
        .unwrap_or(i32::MIN)
    }

    /// Runs inexpensive, consensus-critical block checks that don't require script execution. If
    /// successful, returns the list of [`Txid`]s computed for the merkle root check.
    ///
    /// This function delegates all the validation to two helpers:
    /// - [`BlockExt::check_block_structure`], which verifies the header merkle root matches the
    ///   block's txids, the witness commitment is present and correct (when there are SegWit
    ///   transactions), and the total block weight is within the 4,000,000 WU limit
    /// - [`Consensus::check_bip34`], which verifies the BIP34 coinbase-encoded height once
    ///   activated (at `bip34_height`)
    pub fn check_block(&self, block: &Block, height: u32) -> Result<Vec<Txid>, BlockchainError> {
        let txids = block.check_block_structure()?;

        self.check_bip34(block, height)?;

        Ok(txids)
    }

    /// Checks that the block height encoded in the coinbase input's scriptsig is correct,
    /// as required by [BIP34](https://github.com/bitcoin/bips/blob/master/bip-0034.mediawiki).
    pub fn check_bip34(&self, block: &Block, height: u32) -> Result<(), BlockchainError> {
        let bip34_height = self.parameters.params.bip34_height;
        // If bip34 is active, check that the encoded block height is correct
        if height >= bip34_height && Self::get_bip34_height(block) != Some(height) {
            Err(BlockValidationErrors::BadBip34)?;
        }

        Ok(())
    }

    /// Validates a block under AssumeValid SwiftSync, where previous outputs are unavailable,
    /// using the given `unspent_indexes` hints and the secret, uniformly random `salt`
    /// chosen for this IBD session.
    ///
    /// Returns the resulting [`SwiftSyncAgg`], together with the total unspent amount that
    /// has been locked in this block (i.e., the amount from outputs that remain unspent
    /// during SwiftSync).
    ///
    /// This performs all consensus checks that do not require previous outputs, then:
    /// - adds hinted spent outputs to the aggregator,
    /// - removes all non-coinbase inputs from the aggregator,
    /// - sums the value locked in hinted unspent outputs **and** unspendable outputs.
    ///
    /// The returned amount is used at the end of SwiftSync to check that the total created
    /// supply does not exceed the expected limit.
    ///
    /// #### Regarding amount checks
    ///
    /// Since previous outputs are unavailable, this does **not** verify the coinbase reward,
    /// which depends on total fees (out - in amounts). As a result, the total supply check
    /// described above is weaker than the amount checks performed in traditional AssumeValid.
    /// P2SH and witness sigop costs likewise require previous outputs and are assumed here;
    /// [`Consensus::check_block`] still enforces Bitcoin Core's legacy block-wide sigop limit.
    ///
    /// In theory, an attacker with majority hashpower and the ability to insert an invalid
    /// AssumeValid hash into the Floresta codebase could make us accept a chain with excess
    /// coins by claiming historically unclaimed block rewards, while still staying below the
    /// maximum theoretical supply that we check.
    ///
    /// In practice, this does not materially change the trust model, since an attacker with
    /// those capabilities could already make us accept invalid scripts and thereby steal far
    /// more coins than could be created from historically unclaimed block rewards.
    pub fn process_block_swiftsync(
        &self,
        block: &Block,
        height: u32,
        unspent_indexes: &HashSet<u32>,
        salt: &SipHashKeys,
    ) -> Result<SwiftSyncDelta, BlockchainError> {
        let txids = self.check_block(block, height)?;

        let utreexo_adds = udata::proof_util::get_block_adds_from_hints(
            block,
            &txids,
            height,
            block.block_hash(),
            unspent_indexes,
        );
        let (agg, amount) =
            Self::verify_block_transactions_swiftsync(height, block, txids, unspent_indexes, salt)?;

        Ok(SwiftSyncDelta {
            aggregator_delta: agg,
            unspent_amount: amount,
            utreexo_adds,
        })
    }

    /// Validates a SwiftSync block, including scripts, using leaf-only undo data.
    ///
    /// Unlike the AssumeValid path, the aggregate commits to every spent output's amount,
    /// creation height, coinbase flag and scriptPubKey as well as its outpoint. Same-block
    /// inputs use the actual creating transaction, never peer-provided undo metadata.
    /// `inputs` is consumed by ordinary block transaction validation without cloning it.
    ///
    /// Undo data is not authenticated until the session aggregate cancels. An error here
    /// therefore must abort SwiftSync, not invalidate the block's chain headers.
    pub fn process_block_swiftsync_full(
        &self,
        block: &Block,
        height: u32,
        unspent_indexes: &HashSet<u32>,
        salt: &SipHashKeys,
        inputs: HashMap<OutPoint, UtxoData>,
        lock_time_cutoff: LockTimeCutoff,
    ) -> Result<SwiftSyncDelta, BlockchainError> {
        self.process_block_swiftsync_full_with(
            (block, height),
            unspent_indexes,
            salt,
            inputs,
            lock_time_cutoff,
            &mut |transaction, spent_utxos, flags| {
                Self::verify_scripts_if_enabled(transaction, spent_utxos, true, flags)
            },
        )
    }

    /// Validates a full SwiftSync block while deferring branch-independent signature checks.
    ///
    /// Script execution and checks needed to resolve script branches finish before returning.
    /// The returned delta is provisional until all pending checks succeed. Without explicit
    /// experimental opt-in, this uses synchronous validation and returns no pending checks.
    #[cfg(feature = "experimental-script")]
    pub fn prepare_block_swiftsync_full(
        &self,
        block: &Block,
        height: u32,
        unspent_indexes: &HashSet<u32>,
        salt: &SipHashKeys,
        inputs: HashMap<OutPoint, UtxoData>,
        lock_time_cutoff: LockTimeCutoff,
    ) -> Result<PreparedSwiftSyncBlock, BlockchainError> {
        let mut scripts = Vec::with_capacity(block.txdata.len().saturating_sub(1));
        let delta = self.process_block_swiftsync_full_with(
            (block, height),
            unspent_indexes,
            salt,
            inputs,
            lock_time_cutoff,
            &mut |transaction, spent_utxos, flags| {
                if let Some(verifier) = experimental_script_verifier() {
                    let prevouts = spent_utxos
                        .iter()
                        .map(|utxo| &utxo.txout)
                        .collect::<Vec<_>>();
                    let txid = transaction.compute_txid();
                    let pending = floresta_script::prepare_transaction(
                        transaction,
                        &prevouts,
                        flags,
                        verifier,
                    )
                    .map_err(|err| tx_err!(|| txid, ScriptValidationError, err.to_string()))?;
                    scripts.push((txid, pending));
                    Ok(())
                } else {
                    Self::verify_scripts_if_enabled(transaction, spent_utxos, true, flags)
                }
            },
        )?;
        Ok(PreparedSwiftSyncBlock { delta, scripts })
    }

    fn process_block_swiftsync_full_with(
        &self,
        (block, height): (&Block, u32),
        unspent_indexes: &HashSet<u32>,
        salt: &SipHashKeys,
        mut inputs: HashMap<OutPoint, UtxoData>,
        lock_time_cutoff: LockTimeCutoff,
        scripts: &mut impl FnMut(&Transaction, &[UtxoData], u32) -> Result<(), BlockchainError>,
    ) -> Result<SwiftSyncDelta, BlockchainError> {
        let txids = self.check_block(block, height)?;
        let transactions: HashMap<_, _> = txids
            .iter()
            .copied()
            .zip(block.txdata.iter().enumerate())
            .collect();
        let mut agg = SwiftSyncAgg::zero();
        let mut unspent_amount = Amount::ZERO;
        let mut output_index = 0;

        // Do not let supplied undo data make an intra-block output available prematurely.
        inputs.retain(|outpoint, _| {
            !transactions
                .get(&outpoint.txid)
                .is_some_and(|(_, tx)| (outpoint.vout as usize) < tx.output.len())
        });
        for (n, (tx, txid)) in block.txdata.iter().zip(&txids).enumerate() {
            if n != 0 {
                for input in &tx.input {
                    let outpoint = input.previous_output;
                    if let Some((creator_index, output)) =
                        transactions.get(&outpoint.txid).and_then(|(index, tx)| {
                            tx.output
                                .get(outpoint.vout as usize)
                                .map(|output| (*index, output))
                        })
                    {
                        agg.remove_utxo(salt, &outpoint, output, height, creator_index == 0);
                    } else {
                        let utxo = inputs
                            .get(&outpoint)
                            .ok_or_else(|| tx_err!(|| *txid, UtxoNotFound, outpoint))?;
                        agg.remove_utxo(
                            salt,
                            &outpoint,
                            &utxo.txout,
                            utxo.creation_height,
                            utxo.is_coinbase,
                        );
                    }
                }
            } else if block.is_bip30_unspendable(height) {
                continue;
            }

            let mut output_midstate = None;
            let header_code = (height << 1) | u32::from(n == 0);
            for (vout, output) in tx.output.iter().enumerate() {
                if Self::is_unspendable(&output.script_pubkey) {
                    unspent_amount = unspent_amount
                        .checked_add(output.value)
                        .unwrap_or(Amount::MAX);
                    continue;
                }
                if unspent_indexes.contains(&output_index) {
                    unspent_amount = unspent_amount
                        .checked_add(output.value)
                        .unwrap_or(Amount::MAX);
                } else {
                    let midstate = output_midstate
                        .get_or_insert_with(|| TxidHashMidstate::new(salt, txid.as_byte_array()));
                    agg.add_utxo_with_vout(midstate.clone(), vout as u32, output, header_code);
                }
                output_index += 1;
            }
        }

        #[cfg(feature = "bitcoinkernel")]
        let flags = self
            .parameters
            .get_validation_flags(height, block.block_hash());
        #[cfg(not(feature = "bitcoinkernel"))]
        let flags = self.parameters.get_sigop_flags(block.block_hash());
        Self::verify_block_transactions_with(
            height,
            lock_time_cutoff,
            inputs,
            &block.txdata,
            self.get_subsidy(height),
            flags,
            scripts,
        )?;
        let utreexo_adds = udata::proof_util::get_block_adds_from_hints(
            block,
            &txids,
            height,
            block.block_hash(),
            unspent_indexes,
        );
        Ok(SwiftSyncDelta {
            aggregator_delta: agg,
            unspent_amount,
            utreexo_adds,
        })
    }

    /// Removes and returns the UTXO spent by `input`.
    ///
    /// Removing inputs here is consensus-critical: a later transaction in the same block must not
    /// be able to spend the same output. Fails if the UTXO is missing or was already spent.
    fn take_utxo<F: Fn() -> Txid>(
        input: &TxIn,
        utxos: &mut HashMap<OutPoint, UtxoData>,
        txid: F,
    ) -> Result<UtxoData, TransactionError> {
        utxos
            .remove(&input.previous_output)
            .ok_or_else(|| tx_err!(txid, UtxoNotFound, input.previous_output))
    }

    /// Returns whether a transaction's absolute lock time is final for a candidate block.
    ///
    /// Zero `nLockTime` is final. Otherwise, height and time locks must be below
    /// `height` and `lock_time_cutoff`, respectively. `nLockTime` is disabled when
    /// every input has a final `nSequence`.
    ///
    /// The cutoff is the block timestamp before BIP113 and the previous block's
    /// Median Time Past (MTP) afterward.
    ///
    /// Mirrors Bitcoin Core's IsFinalTx:
    /// <https://github.com/bitcoin/bitcoin/blob/v31.0/src/consensus/tx_verify.cpp#L17-L37>
    fn is_final_transaction(
        transaction: &Transaction,
        height: u32,
        lock_time_cutoff: LockTimeCutoff,
    ) -> bool {
        if transaction.lock_time == absolute::LockTime::ZERO {
            return true;
        }

        let lock_time_reached = match transaction.lock_time {
            absolute::LockTime::Blocks(lock_height) => lock_height.to_consensus_u32() < height,
            absolute::LockTime::Seconds(lock_time) => {
                lock_time.to_consensus_u32() < lock_time_cutoff.value()
            }
        };

        lock_time_reached
            || transaction
                .input
                .iter()
                .all(|input| input.sequence.is_final())
    }

    /// Rejects scripts that exceed the execution-size limit or begin with `OP_RETURN`.
    fn validate_script_size<F: Fn() -> Txid>(
        script: &ScriptBuf,
        txid: F,
    ) -> Result<(), TransactionError> {
        if Self::is_unspendable(script) {
            return Err(tx_err!(txid, ScriptError));
        }
        Ok(())
    }

    /// Validates the coinbase transaction's input. The checks on the outputs require context about
    /// the block and are performed by [`Consensus::verify_block_transactions`].
    pub fn verify_coinbase(tx: &Transaction) -> Result<(), TransactionError> {
        let txid = || tx.compute_txid();
        let input = match tx.input.as_slice() {
            [i] => i,
            _ => return Err(tx_err!(txid, InvalidCoinbase, "Coinbase must have 1 input")),
        };

        // The PrevOut of the coinbase input must be null
        if !input.previous_output.is_null() {
            return Err(tx_err!(txid, InvalidCoinbase, "Invalid Coinbase PrevOut"));
        }

        // The scriptsig size must be between 2 and 100 bytes
        // https://github.com/bitcoin/bitcoin/blob/v28.0/src/consensus/tx_check.cpp#L49
        let size = input.script_sig.len();
        if !(2..=100).contains(&size) {
            return Err(tx_err!(txid, InvalidCoinbase, "Invalid ScriptSig size"));
        }

        Ok(())
    }

    // TODO remove this once https://github.com/rust-bitcoin/rust-bitcoin/pull/3585 makes it into a
    // rust-bitcoin stable release (i.e., 0.33).
    pub fn get_bip34_height(block: &Block) -> Option<u32> {
        let cb = block.coinbase()?;
        let input = cb.input.first()?;
        let push = input.script_sig.instructions_minimal().next()?;

        match push {
            Ok(script::Instruction::PushBytes(b)) => {
                let h = script::read_scriptint(b.as_bytes()).ok()?;
                Some(h as u32)
            }

            Ok(script::Instruction::Op(opcode)) => {
                let opcode = opcode.to_u8();
                if (0x51..=0x60).contains(&opcode) {
                    Some(opcode as u32 - 0x50)
                } else {
                    None
                }
            }

            _ => None,
        }
    }

    /// Checks if a testnet4 block is compliant with the anti-timewarp rules of BIP94.
    ///
    /// a. The block's nTime field MUST be greater than or equal to the nTime
    /// field of the immediately prior block minus 600 seconds
    pub fn check_bip94_time(
        block: &BlockHeader,
        prev_block: &BlockHeader,
    ) -> Result<(), BlockValidationErrors> {
        if block.time < (prev_block.time - 600) {
            return Err(BlockValidationErrors::BIP94TimeWarp);
        }

        Ok(())
    }

    /// Calculates the next target for the proof of work algorithm, given the
    /// first and last block headers inside a difficulty adjustment period.
    pub fn calc_next_work_required(
        last_block: &BlockHeader,
        first_block: &BlockHeader,
        params: ChainParams,
    ) -> Target {
        let actual_timespan = last_block.time.saturating_sub(first_block.time);
        // from bip 94:
        //  a. The base difficulty value MUST be taken from the first block of the previous
        //     difficulty period
        //
        //  b. NOT from the last block as in previous implementations
        let bits = match params.enforce_bip94 {
            true => first_block.bits,
            false => last_block.bits,
        };

        CompactTarget::from_next_work_required(bits, actual_timespan as u64, params).into()
    }

    /// Updates our accumulator with the new block. This is done by calculating the new
    /// root hash of the accumulator, and then verifying the proof of inclusion of the
    /// deleted nodes. If the proof is valid, we return the new accumulator. Otherwise,
    /// we return an error.
    /// This function is pure, it doesn't modify the accumulator, but returns a new one.
    pub fn update_acc(
        acc: &Stump,
        block: &Block,
        height: u32,
        proof: Proof,
        del_hashes: Vec<sha256::Hash>,
    ) -> Result<Stump, BlockchainError> {
        let block_hash = block.block_hash();

        // Check if there is a spend of an unspendable UTXO (BIP30)
        if Self::contains_unspendable_utxo(&del_hashes) {
            Err(BlockValidationErrors::UnspendableUTXO)?;
        }

        // Convert to BitcoinNodeHash, from rustreexo
        let del_hashes: Vec<_> = del_hashes
            .into_iter()
            .map(|hash| BitcoinNodeHash::Some(hash.to_byte_array()))
            .collect();

        let adds = udata::proof_util::get_block_adds(block, height, block_hash);

        // Update the accumulator
        let acc = acc.modify(&adds, &del_hashes, &proof)?;
        Ok(acc)
    }

    fn contains_unspendable_utxo(del_hashes: &[sha256::Hash]) -> bool {
        del_hashes.iter().any(|hash| {
            let bytes = hash.as_ref();
            bytes == UNSPENDABLE_BIP30_UTXO_91722 || bytes == UNSPENDABLE_BIP30_UTXO_91812
        })
    }
}

/// An order-independent 128-bit SwiftSync aggregator over outpoints or full UTXO commitments.
pub mod swift_sync_agg {
    use core::ops::Add;
    use core::ops::AddAssign;

    use bitcoin::OutPoint;
    use bitcoin::TxOut;
    use bitcoin::hashes::Hash;
    use bitcoin::hashes::HashEngine;
    use bitcoin::hashes::siphash24;

    #[derive(Default)]
    /// A pair of `SipHash24` secret keys, used as the [`SwiftSyncAgg`] session salt.
    pub struct SipHashKeys {
        k0: u64,
        k1: u64,
        k2: u64,
        k3: u64,
    }

    impl SipHashKeys {
        #[inline]
        /// Construct a new pair of `SipHash24` keys from `(k0, k1)` and `(k2, k3)`.
        pub fn new(k0: u64, k1: u64, k2: u64, k3: u64) -> Self {
            Self { k0, k1, k2, k3 }
        }
    }

    #[derive(Clone)]
    /// Cached SipHash state after hashing a `txid`.
    ///
    /// This allows hashing multiple outpoints of the form `txid || vout_le` efficiently by
    /// reusing the work for the shared 32-byte `txid` prefix.
    pub struct TxidHashMidstate {
        base0: siphash24::HashEngine,
        base1: siphash24::HashEngine,
    }

    impl TxidHashMidstate {
        /// Create a midstate by initializing both SipHash engines and inputting `txid`.
        pub fn new(keys: &SipHashKeys, txid: &[u8; 32]) -> Self {
            let mut midstate = Self {
                base0: siphash24::HashEngine::with_keys(keys.k0, keys.k1),
                base1: siphash24::HashEngine::with_keys(keys.k2, keys.k3),
            };

            midstate.base0.input(txid);
            midstate.base1.input(txid);

            midstate
        }

        /// Finalize the hash for an `OutPoint` with this cached `txid` and the provided `vout`.
        pub fn finalize_with_vout(mut self, vout: u32) -> (u64, u64) {
            let vout_le = vout.to_le_bytes();

            self.base0.input(&vout_le);
            self.base1.input(&vout_le);

            let a = siphash24::Hash::from_engine_to_u64(self.base0);
            let b = siphash24::Hash::from_engine_to_u64(self.base1);

            (a, b)
        }

        fn finalize_with_utxo(mut self, vout: u32, txout: &TxOut, header_code: u32) -> (u64, u64) {
            let vout = vout.to_le_bytes();
            let amount = txout.value.to_sat().to_le_bytes();
            let header_code = header_code.to_le_bytes();
            for engine in [&mut self.base0, &mut self.base1] {
                engine.input(&vout);
                engine.input(&amount);
                engine.input(&header_code);
                engine.input(txout.script_pubkey.as_bytes());
            }
            (
                siphash24::Hash::from_engine_to_u64(self.base0),
                siphash24::Hash::from_engine_to_u64(self.base1),
            )
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    /// An order-independent 128-bit SwiftSync aggregator.
    ///
    /// Adds and removes `OutPoint`s by hashing the preimage `txid || vout_le` with **two**
    /// `SipHash24` instances. Each instance uses its own independent 128-bit key (together,
    /// a 32-byte secret), which must be uniformly random to avoid adversarially chosen
    /// collisions.
    /// Full-validation methods extend this preimage with the encoded height/coinbase
    /// flag, amount and scriptPubKey bytes, authenticating the spent-output metadata.
    ///
    /// The two resulting `u64` values are accumulated into the two 64-bit limbs using
    /// wrapping add/sub. If the same multiset of outpoints is added and removed under the
    /// same secret, the accumulator returns to zero.
    ///
    /// The 32-byte [`SipHashKeys`] **must remain constant for the entire session**.
    /// Changing it breaks cancellation.
    ///
    /// Full validation uses [`Self::add_utxo`] and [`Self::remove_utxo`] instead, committing
    /// to `txid || vout_le || amount_le || header_code_le || scriptPubKey`, where
    /// `header_code = (creation_height << 1) | is_coinbase`. The script is the final,
    /// variable-length field, so this encoding is unambiguous without allocating a buffer.
    /// Outpoint-only and full commitments must never be mixed within a session.
    ///
    /// # Example
    /// ```
    /// use bitcoin::OutPoint;
    /// use bitcoin::Txid;
    /// use bitcoin::hashes::Hash;
    /// use floresta_chain::swift_sync_agg::SipHashKeys;
    /// use floresta_chain::swift_sync_agg::SwiftSyncAgg;
    ///
    /// let keys = SipHashKeys::new(1, 2, 3, 4); // use uniformly random keys in production
    /// let outpoint = OutPoint::new(Txid::all_zeros(), 0);
    /// let mut agg = SwiftSyncAgg::zero();
    ///
    /// agg.add(&keys, &outpoint);
    /// assert!(!agg.is_zero());
    ///
    /// agg.remove(&keys, &outpoint);
    /// assert!(agg.is_zero());
    /// ```
    pub struct SwiftSyncAgg(u64, u64);

    impl SwiftSyncAgg {
        #[inline]
        /// Initializes an aggregator with zero value.
        pub const fn zero() -> Self {
            Self(0, 0)
        }

        #[inline]
        /// Whether the aggregator is zero.
        pub fn is_zero(&self) -> bool {
            self.0 == 0 && self.1 == 0
        }

        /// Adds an `OutPoint` to the aggregator.
        pub fn add(&mut self, salt: &SipHashKeys, outpoint: &OutPoint) {
            let hash = Self::hash_outpoint(salt, outpoint);

            *self = self.wrapping_add(hash);
        }

        /// Adds an `OutPoint` to the aggregator using a `SipHash24` midstate for the `txid`.
        pub fn add_with_vout(&mut self, hasher: TxidHashMidstate, vout: u32) {
            let hash = hasher.finalize_with_vout(vout);

            *self = self.wrapping_add(hash);
        }

        /// Removes an `OutPoint` from the aggregator.
        pub fn remove(&mut self, salt: &SipHashKeys, outpoint: &OutPoint) {
            let hash = Self::hash_outpoint(salt, outpoint);

            *self = self.wrapping_sub(hash);
        }

        /// Adds an output with its consensus metadata for full-validation SwiftSync.
        pub fn add_utxo(
            &mut self,
            salt: &SipHashKeys,
            outpoint: &OutPoint,
            txout: &TxOut,
            creation_height: u32,
            is_coinbase: bool,
        ) {
            *self = self.wrapping_add(Self::hash_utxo(
                salt,
                outpoint,
                txout,
                creation_height,
                is_coinbase,
            ));
        }

        /// Adds a full output commitment while reusing its transaction's hashed prefix.
        pub(super) fn add_utxo_with_vout(
            &mut self,
            hasher: TxidHashMidstate,
            vout: u32,
            txout: &TxOut,
            header_code: u32,
        ) {
            *self = self.wrapping_add(hasher.finalize_with_utxo(vout, txout, header_code));
        }

        /// Removes an output with its consensus metadata for full-validation SwiftSync.
        pub fn remove_utxo(
            &mut self,
            salt: &SipHashKeys,
            outpoint: &OutPoint,
            txout: &TxOut,
            creation_height: u32,
            is_coinbase: bool,
        ) {
            *self = self.wrapping_sub(Self::hash_utxo(
                salt,
                outpoint,
                txout,
                creation_height,
                is_coinbase,
            ));
        }

        fn hash_utxo(
            keys: &SipHashKeys,
            outpoint: &OutPoint,
            txout: &TxOut,
            creation_height: u32,
            is_coinbase: bool,
        ) -> (u64, u64) {
            TxidHashMidstate::new(keys, outpoint.txid.as_byte_array()).finalize_with_utxo(
                outpoint.vout,
                txout,
                (creation_height << 1) | u32::from(is_coinbase),
            )
        }

        /// Hashes the given `OutPoint` to a pair of `u64` values.
        pub(crate) fn hash_outpoint(keys: &SipHashKeys, outpoint: &OutPoint) -> (u64, u64) {
            let mut bytes = [0u8; 36];
            bytes[..32].copy_from_slice(outpoint.txid.as_byte_array());
            bytes[32..36].copy_from_slice(&outpoint.vout.to_le_bytes());

            let a = Self::sip64(keys.k0, keys.k1, &bytes);
            let b = Self::sip64(keys.k2, keys.k3, &bytes);
            (a, b)
        }

        fn sip64(k0: u64, k1: u64, msg: &[u8]) -> u64 {
            let mut h = siphash24::HashEngine::with_keys(k0, k1);
            h.input(msg);
            siphash24::Hash::from_engine_to_u64(h)
        }

        fn wrapping_add(&self, rhs: (u64, u64)) -> Self {
            Self(self.0.wrapping_add(rhs.0), self.1.wrapping_add(rhs.1))
        }

        fn wrapping_sub(&self, rhs: (u64, u64)) -> Self {
            Self(self.0.wrapping_sub(rhs.0), self.1.wrapping_sub(rhs.1))
        }
    }

    impl Add for SwiftSyncAgg {
        type Output = Self;

        #[inline]
        fn add(self, rhs: Self) -> Self::Output {
            self.wrapping_add((rhs.0, rhs.1))
        }
    }

    impl AddAssign for SwiftSyncAgg {
        #[inline]
        fn add_assign(&mut self, rhs: Self) {
            *self = self.wrapping_add((rhs.0, rhs.1));
        }
    }
}

#[cfg(test)]
mod tests {
    use core::str::FromStr;

    use bitcoin::Amount;
    use bitcoin::Network;
    use bitcoin::OutPoint;
    use bitcoin::ScriptBuf;
    use bitcoin::Sequence;
    use bitcoin::Transaction;
    use bitcoin::TxIn;
    use bitcoin::Txid;
    use bitcoin::Weight;
    use bitcoin::Witness;
    use bitcoin::absolute::LockTime;
    use bitcoin::consensus::encode::deserialize_hex;
    use bitcoin::constants::genesis_block;
    use bitcoin::hashes::Hash;
    use bitcoin::opcodes::OP_TRUE;
    use bitcoin::opcodes::Opcode;
    use bitcoin::opcodes::all::OP_CHECKMULTISIG;
    use bitcoin::opcodes::all::OP_CHECKSIG;
    use bitcoin::opcodes::all::OP_NOP;
    use bitcoin::opcodes::all::OP_PUSHNUM_1;
    use bitcoin::opcodes::all::OP_PUSHNUM_2;
    use bitcoin::opcodes::all::OP_PUSHNUM_3;
    use bitcoin::opcodes::all::OP_PUSHNUM_4;
    use bitcoin::opcodes::all::OP_PUSHNUM_5;
    use bitcoin::opcodes::all::OP_PUSHNUM_6;
    use bitcoin::opcodes::all::OP_PUSHNUM_7;
    use bitcoin::opcodes::all::OP_PUSHNUM_8;
    use bitcoin::opcodes::all::OP_PUSHNUM_9;
    use bitcoin::opcodes::all::OP_PUSHNUM_10;
    use bitcoin::opcodes::all::OP_PUSHNUM_11;
    use bitcoin::opcodes::all::OP_PUSHNUM_12;
    use bitcoin::opcodes::all::OP_PUSHNUM_13;
    use bitcoin::opcodes::all::OP_PUSHNUM_14;
    use bitcoin::opcodes::all::OP_PUSHNUM_15;
    use bitcoin::opcodes::all::OP_PUSHNUM_16;
    use bitcoin::script::PushBytesBuf;
    use bitcoin::transaction::Version;
    use floresta_common::assert_err;
    use floresta_common::assert_ok;
    use rand::Rng;
    use rand::SeedableRng;
    use rand::rand_core::UnwrapErr;
    use rand::rngs::StdRng;
    use rand::rngs::SysRng;
    use rand::seq::SliceRandom;

    use super::*;
    use crate::pruned_utreexo::chainparams::VERIFY_P2SH;
    use crate::pruned_utreexo::chainparams::VERIFY_WITNESS;
    use crate::test_utils::*;
    use crate::txin;
    use crate::txout;

    fn same_block_spend_fixture() -> (Vec<Transaction>, HashMap<OutPoint, UtxoData>) {
        let proof_outpoint = dummy_outpoint();
        let coinbase = build_tx(
            vec![txin!(
                OutPoint::null(),
                ScriptBuf::from_bytes(vec![0x00, 0x00])
            )],
            vec![txout!(50, ScriptBuf::new())],
        );
        let parent = build_tx(
            vec![txin!(proof_outpoint)],
            vec![txout!(100, ScriptBuf::new())],
        );
        let child = build_tx(
            vec![txin!(OutPoint::new(parent.compute_txid(), 0))],
            vec![txout!(100, ScriptBuf::new())],
        );
        let utxos = HashMap::from([(
            proof_outpoint,
            UtxoData {
                txout: txout!(100, ScriptBuf::new()),
                is_coinbase: false,
                creation_height: 1,
                creation_time: 0,
            },
        )]);

        (vec![coinbase, parent, child], utxos)
    }

    #[test]
    fn block_transactions_accept_same_block_spends_in_order() {
        let (transactions, utxos) = same_block_spend_fixture();

        Consensus::verify_block_transactions(
            2,
            LockTimeCutoff::Mtp(0),
            utxos,
            &transactions,
            Amount::from_sat(50),
            false,
            0,
        )
        .expect("an output may be spent by a later transaction in the block");
    }

    #[test]
    fn block_transactions_enforce_same_block_relative_locks() {
        for cutoff in [
            LockTimeCutoff::HeaderTime(10_000),
            LockTimeCutoff::Mtp(10_000),
        ] {
            for (sequence, zero_lock) in [
                (Sequence::from_height(0), true),
                (Sequence::from_height(1), false),
                (Sequence::from_512_second_intervals(0), true),
                (Sequence::from_512_second_intervals(1), false),
            ] {
                let (mut transactions, utxos) = same_block_spend_fixture();
                transactions[2].input[0].sequence = sequence;
                let result = Consensus::verify_block_transactions(
                    2,
                    cutoff,
                    utxos,
                    &transactions,
                    Amount::from_sat(50),
                    false,
                    0,
                );

                if zero_lock || matches!(cutoff, LockTimeCutoff::HeaderTime(_)) {
                    result.expect("same-block spend must satisfy this relative lock");
                } else {
                    match result {
                        Err(BlockchainError::TransactionError(error)) => {
                            assert_eq!(error.txid, transactions[2].compute_txid());
                            assert_eq!(error.error, BlockValidationErrors::BadRelativeLockTime);
                        }
                        other => panic!("expected BadRelativeLockTime, got {other:?}"),
                    }
                }
            }
        }
    }

    fn tx_with_lock_time(lock_time: LockTime, sequence: Sequence) -> Transaction {
        Transaction {
            version: Version::TWO,
            lock_time,
            input: vec![txin!(dummy_outpoint(), ScriptBuf::new(), sequence)],
            output: vec![txout!(1, ScriptBuf::new())],
        }
    }

    const ZERO_HEIGHT: u32 = 0;
    const ZERO_BLOCK_TIME: u32 = 0;

    #[test]
    fn final_transaction_accepts_final_sequence() {
        let height_locked = tx_with_lock_time(LockTime::from_height(101).unwrap(), Sequence::MAX);
        let time_locked =
            tx_with_lock_time(LockTime::from_time(500_000_001).unwrap(), Sequence::MAX);

        assert!(Consensus::is_final_transaction(
            &height_locked,
            ZERO_HEIGHT,
            LockTimeCutoff::Mtp(ZERO_BLOCK_TIME)
        ));
        assert!(Consensus::is_final_transaction(
            &time_locked,
            ZERO_HEIGHT,
            LockTimeCutoff::Mtp(ZERO_BLOCK_TIME)
        ));
    }

    #[test]
    fn final_transaction_checks_height_locks_strictly() {
        let height = 100;

        let below_height = tx_with_lock_time(
            LockTime::from_height(height - 1).unwrap(),
            Sequence::ENABLE_LOCKTIME_NO_RBF,
        );
        let at_height = tx_with_lock_time(
            LockTime::from_height(height).unwrap(),
            Sequence::ENABLE_LOCKTIME_NO_RBF,
        );
        let above_height = tx_with_lock_time(
            LockTime::from_height(height + 1).unwrap(),
            Sequence::ENABLE_LOCKTIME_NO_RBF,
        );

        assert!(Consensus::is_final_transaction(
            &below_height,
            height,
            LockTimeCutoff::Mtp(ZERO_BLOCK_TIME)
        ));
        assert!(!Consensus::is_final_transaction(
            &at_height,
            height,
            LockTimeCutoff::Mtp(ZERO_BLOCK_TIME)
        ));
        assert!(!Consensus::is_final_transaction(
            &above_height,
            height,
            LockTimeCutoff::Mtp(ZERO_BLOCK_TIME)
        ));
    }

    #[test]
    fn final_transaction_checks_time_locks_strictly() {
        let cutoff = 500_000_100;

        let below_cutoff = tx_with_lock_time(
            LockTime::from_time(cutoff - 1).unwrap(),
            Sequence::ENABLE_LOCKTIME_NO_RBF,
        );
        let at_cutoff = tx_with_lock_time(
            LockTime::from_time(cutoff).unwrap(),
            Sequence::ENABLE_LOCKTIME_NO_RBF,
        );
        let above_cutoff = tx_with_lock_time(
            LockTime::from_time(cutoff + 1).unwrap(),
            Sequence::ENABLE_LOCKTIME_NO_RBF,
        );

        assert!(Consensus::is_final_transaction(
            &below_cutoff,
            ZERO_HEIGHT,
            LockTimeCutoff::Mtp(cutoff)
        ));
        assert!(!Consensus::is_final_transaction(
            &at_cutoff,
            ZERO_HEIGHT,
            LockTimeCutoff::Mtp(cutoff)
        ));
        assert!(!Consensus::is_final_transaction(
            &above_cutoff,
            ZERO_HEIGHT,
            LockTimeCutoff::Mtp(cutoff)
        ));
    }

    #[cfg(feature = "bitcoinkernel")]
    /// Some made up transactions that test our script limits checks.
    /// Here's what is wrong with each transaction:
    ///     - tx1: Too many ops (512, should be <= 201)
    ///     - tx2: It's ok, just huge
    ///     - tx3: Script push too big (520, should be <= 520)
    ///     - tx4: Script sig is too big
    ///     - tx5: Also Ok, but a big script on p2sh
    ///     - tx6: Too many sig ops (201, should be <= 201)
    ///     - tx7: Executed OPs limit exceeded
    const TX_VALIDATION_CASES_LEGACY: &[&str] = &[
        "0200000001fdaf053eeaeed2e96594b542792417c6c223fa8571e88d31e296b1a655c81eb500000000fd0306012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901294d000275757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575750000000001260200000000000017a9144e0c22952fa87a99064f93f77a74fb2e0184f04d8700000000:260200000000000017a9144e0c22952fa87a99064f93f77a74fb2e0184f04d87",
        "02000000013b4568b6d740e1625710ec49e6ce994e79ad55d7d1eef03cd945d5667229c05200000000fdcb04012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901294cc97575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575750000000001260200000000000017a91436f39a404b67ec67516b353b30c3766b33609dec8700000000:260200000000000017a91436f39a404b67ec67516b353b30c3766b33609dec87",
        "02000000010f5f070f769b7d6290882dfd8659150e781f4ea7f19c2f5d93a9917aebd7d54500000000fd970501290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901294d0004757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575750000000001260200000000000017a914dba622860b2edd8be5861f0cb204248f6a9f0b9d8700000000:260200000000000017a914dba622860b2edd8be5861f0cb204248f6a9f0b9d87",
        "0200000001540b20c497074bcb8c83869601566749f210ce7965f4e55ec1be9a8f648d743800000000fd9a0801290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901294cc875757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575750000000001260200000000000017a9141ea5312cab0ad9a531c35b9051dc136bebc0669e8700000000:260200000000000017a9141ea5312cab0ad9a531c35b9051dc136bebc0669e87",
        "02000000019ebe6327436c18f978611d3fae6c2f6834cd6fbc08471134bc4bee16f8b9062400000000fdec03012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901294cc86d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d6d0000000001260200000000000017a914a73ee4302bb9a6e5b7c42cae84b7c548638bc0148700000000:260200000000000017a914a73ee4302bb9a6e5b7c42cae84b7c548638bc01487",
        "0200000001cbbe326a4360ed38487a6fd1a091da0c22fd5084127401c3fba1ad52b8a37f3300000000fdec03012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901290129012901294cc8acacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacacac0000000001260200000000000017a914436c244dc646042e3bafb50ff5729a0e80153e708700000000:260200000000000017a914436c244dc646042e3bafb50ff5729a0e80153e7087",
        "020000000139cf57739cb5d08335b7ed529792de34987d763d4856957dcc4b258c9cb1d0d300000000d601ff4cd276767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767676767600000000012602000000000000160014ef814b32b68a6138974b1144603b5c10569eeef600000000:2602000000000000160014ef814b32b68a6138974b1144603b5c10569eeef6",
    ];

    #[test]
    fn test_check_merkle_root() {
        let blocks = [
            genesis_block(Network::Bitcoin),
            genesis_block(Network::Testnet),
            genesis_block(Network::Testnet4),
            genesis_block(Network::Signet),
            genesis_block(Network::Regtest),
            decode_block_866342(),
            decode_block("./testdata/block_367891/raw.zst"),
        ];

        for mut block in blocks {
            assert!(block.check_merkle_root());
            let txids = Consensus::check_merkle_root(&block).expect("merkle roots match");

            // Sanity check: the returned txids are the correct ones
            for (txid, tx) in txids.into_iter().zip(&block.txdata) {
                assert_eq!(txid, tx.compute_txid());
            }

            // Modifying the txdata should invalidate the block
            mutate_block(&mut block);

            assert!(!block.check_merkle_root());
            if Consensus::check_merkle_root(&block).is_some() {
                panic!("merkle roots shouldn't match");
            }
        }
    }

    #[test]
    fn rejects_cve_2012_2459_duplicate_subtree_mutation() {
        let mut block = decode_block_866342();
        block.txdata.truncate(6);
        block.header.merkle_root = block.compute_merkle_root().unwrap();

        assert!(Consensus::check_merkle_root(&block).is_some());

        // CVE-2012-2459:
        // `[1, 2, 3, 4, 5, 6]` and `[1, 2, 3, 4, 5, 6, 5, 6]` have the same Merkle root.
        block.txdata.extend_from_within(4..6);
        assert_eq!(block.txdata.len(), 8);

        // A root-only check accepts it, but consensus mutation detection must reject it.
        assert!(block.check_merkle_root());
        assert!(Consensus::check_merkle_root(&block).is_none());

        let consensus = Consensus::from(Network::Bitcoin);
        assert!(matches!(
            consensus.check_block(&block, 866_342),
            Err(BlockchainError::BlockValidation(
                BlockValidationErrors::BadMerkleRoot
            ))
        ));
    }

    #[test]
    fn test_block_too_big() {
        let height = 866_342;
        let consensus = Consensus::from(Network::Bitcoin);
        let block = build_oversized_866_342();

        // This block is now just over the weight limit, by one unit!
        assert_eq!(block.weight().to_wu(), 4_000_001);
        assert!(block.weight() > Weight::MAX_BLOCK);
        assert_eq!(Weight::MAX_BLOCK.to_wu(), 4_000_000);

        // The txdata commitments match
        assert!(block.check_merkle_root());
        assert!(block.check_witness_commitment());
        Consensus::check_merkle_root(&block).expect("merkle root matches");

        match consensus.check_block(&block, height) {
            Err(BlockchainError::BlockValidation(BlockValidationErrors::BlockTooBig)) => (),
            other => panic!("We should have `BlockValidationErrors::BlockTooBig`, got {other:?}"),
        }
    }

    #[test]
    fn test_check_block() {
        let height = 866_342;
        let consensus = Consensus::from(Network::Bitcoin);
        let block = decode_block_866342();

        let txids = consensus.check_block(&block, height).unwrap();
        let expected_txid = block
            .txdata
            .iter()
            .map(|tx| tx.compute_txid())
            .collect::<Vec<_>>();

        assert_eq!(txids, expected_txid);
    }

    #[test]
    fn test_check_block_bad_bip34() {
        let consensus = Consensus::from(Network::Bitcoin);
        let height = consensus.parameters.params.bip34_height + 3;
        let mut block = decode_block_866342();

        // Encode a different height in the coinbase scriptSig.
        block.txdata[0].input[0].script_sig = ScriptBuf::from_bytes(vec![0x03, 0x01, 0x00, 0x00]);
        update_witness_commitment(&mut block);
        block.header.merkle_root = block.compute_merkle_root().unwrap();

        let error = consensus.check_block(&block, height).unwrap_err();
        assert!(matches!(
            error,
            BlockchainError::BlockValidation(BlockValidationErrors::BadBip34)
        ));

        let height = consensus.parameters.params.bip34_height;
        let error = consensus.check_block(&block, height).unwrap_err();
        assert!(matches!(
            error,
            BlockchainError::BlockValidation(BlockValidationErrors::BadBip34)
        ));
    }

    /// Builds a block whose (single-input) coinbase carries the given `script_sig`, with the
    /// rest of the block left as-is. Only used to exercise BIP34-related checks.
    fn block_with_coinbase_scriptsig(script_sig: ScriptBuf) -> Block {
        let tx = Transaction {
            version: Version::ONE,
            lock_time: LockTime::ZERO,
            input: vec![TxIn {
                previous_output: OutPoint::null(),
                script_sig,
                sequence: Sequence::MAX,
                witness: Witness::default(),
            }],
            output: Vec::new(),
        };

        let mut block = decode_block_866342();
        block.txdata = vec![tx];
        block
    }

    /// Encodes `height` as a minimal numeric push, which is what BIP34 requires miners to
    /// include in the coinbase scriptsig. For `1..=16`, this yields the `OP_1`..`OP_16`
    /// opcodes; any other value yields a minimal data push.
    fn bip34_scriptsig(height: i64) -> ScriptBuf {
        bitcoin::script::Builder::new()
            .push_int(height)
            .into_script()
    }

    #[test]
    fn test_check_bip34_accepts_matching_encoded_height() {
        let consensus = Consensus::from(Network::Bitcoin);
        let bip34_height = consensus.parameters.params.bip34_height;

        // Within the activation range, a correctly encoded height passes the check
        for height in [bip34_height, 866_342] {
            let block = block_with_coinbase_scriptsig(bip34_scriptsig(height as i64));
            assert_ok!(consensus.check_bip34(&block, height));
        }

        // The real block mined at height 866,342 also carries the correct height
        let block = decode_block_866342();
        assert_ok!(consensus.check_bip34(&block, 866_342));

        // Below the activation height the height isn't validated at all, so even a
        // block encoding the wrong height passes
        let block = block_with_coinbase_scriptsig(bip34_scriptsig(866_342));
        assert_ok!(consensus.check_bip34(&block, 100));

        // The same goes for a coinbase that doesn't encode any height
        let block = block_with_coinbase_scriptsig(ScriptBuf::new());
        assert_ok!(consensus.check_bip34(&block, bip34_height - 1));
    }

    #[test]
    fn test_check_bip34_rejects_wrong_encoded_height() {
        let consensus = Consensus::from(Network::Bitcoin);
        let height = 866_342;

        // The coinbase encodes a height that doesn't match the block's actual height
        let block = block_with_coinbase_scriptsig(bip34_scriptsig((height + 1) as i64));

        assert!(matches!(
            consensus.check_bip34(&block, height),
            Err(BlockchainError::BlockValidation(
                BlockValidationErrors::BadBip34
            ))
        ));
    }

    #[test]
    fn test_check_bip34_rejects_missing_encoded_height() {
        let consensus = Consensus::from(Network::Bitcoin);
        let height = consensus.parameters.params.bip34_height;

        // An empty scriptsig doesn't encode any height at all
        let block = block_with_coinbase_scriptsig(ScriptBuf::new());

        assert!(matches!(
            consensus.check_bip34(&block, height),
            Err(BlockchainError::BlockValidation(
                BlockValidationErrors::BadBip34
            ))
        ));
    }

    #[test]
    fn test_check_bip34_enforced_at_activation_height() {
        let consensus = Consensus::from(Network::Bitcoin);
        let bip34_height = consensus.parameters.params.bip34_height;

        // BIP34 becomes active at `bip34_height` itself: the same block that would be
        // accepted one block earlier is rejected exactly at the activation height
        let block = block_with_coinbase_scriptsig(ScriptBuf::new());
        assert_err!(consensus.check_bip34(&block, bip34_height));
    }

    #[test]
    fn test_check_bip34_accepts_op_pushnum_encoding() {
        // Lower the activation height so `OP_1`..`OP_16` encodings are enforced, as they
        // always encode heights below mainnet's BIP34 activation
        let mut consensus = Consensus::from(Network::Bitcoin);
        consensus.parameters.params.bip34_height = 16;
        let height = 16;

        // `OP_16` encodes the number 16
        let scriptsig = bitcoin::script::Builder::new()
            .push_opcode(OP_PUSHNUM_16)
            .into_script();
        let block = block_with_coinbase_scriptsig(scriptsig);
        assert_ok!(consensus.check_bip34(&block, height));

        // An `OP_PUSHNUM` encoding of a different number doesn't match
        let scriptsig = bitcoin::script::Builder::new()
            .push_opcode(OP_PUSHNUM_15)
            .into_script();
        let block = block_with_coinbase_scriptsig(scriptsig);

        assert!(matches!(
            consensus.check_bip34(&block, height),
            Err(BlockchainError::BlockValidation(
                BlockValidationErrors::BadBip34
            ))
        ));
    }

    #[test]
    fn test_legacy_block_sigops_limit() {
        let consensus = Consensus::from(Network::Bitcoin);
        let mut block = genesis_block(Network::Bitcoin);
        let sigop_script = |count| ScriptBuf::from_bytes(vec![OP_CHECKSIG.to_u8(); count]);

        // Legacy sigops cost four units: 20,000 reach the 80,000 limit
        block.txdata[0].output[0].script_pubkey = sigop_script(10_000);
        block.txdata.push(build_tx(
            vec![txin!(dummy_outpoint())],
            vec![txout!(0, sigop_script(10_000))],
        ));
        block.header.merkle_root = block.compute_merkle_root().unwrap();

        let cost: usize = block.txdata.iter().map(|tx| tx.legacy_sigop_cost()).sum();
        assert_eq!(cost, 80_000);
        assert_ok!(consensus.check_block(&block, 0));

        // If we reach 20,001 sigops the cost is 80,004 so it must be rejected
        block.txdata[1].output.push(txout!(0, sigop_script(1)));
        block.header.merkle_root = block.compute_merkle_root().unwrap();

        let cost: usize = block.txdata.iter().map(|tx| tx.legacy_sigop_cost()).sum();
        assert_eq!(cost, 80_004);
        match consensus.check_block(&block, 0) {
            Err(BlockchainError::BlockValidation(BlockValidationErrors::TooManySigops)) => (),
            other => panic!("Expected TooManySigops, got: {other:?}"),
        }
    }

    /// Validates a coinbase plus a P2SH spend at the 80,000-cost boundary.
    ///
    /// Here, push-only means scriptSig is just a data push of the redeem script.
    /// Otherwise it starts with the non-push opcode `OP_CHECKSIG`.
    ///
    /// With `VERIFY_P2SH`, `(extra_redeem_opcode, push_only)` gives:
    /// - `(None, true) -> 80,000`,
    /// - `(Some(OP_CHECKSIG), true) -> 80,004`,
    /// - `(None, false) -> 40,004`,
    /// - `(Some(OP_CHECKSIG), false) -> 40,004`.
    ///
    /// A non-push-only scriptSig makes Core ignore all redeem-script sigops;
    /// only the prepended `OP_CHECKSIG` adds four legacy cost units.
    fn verify_p2sh_sigop_block(
        extra_redeem_opcode: Option<Opcode>,
        push_only: bool,
        flags: u32,
    ) -> Result<(), BlockchainError> {
        // Legacy CHECKMULTISIG costs 20 sigops * 4 units: 500 * 20 * 4 = 40,000.
        let coinbase = build_tx(
            vec![txin!(OutPoint::null(), ScriptBuf::from_bytes(vec![0; 2]))],
            vec![txout!(
                0,
                ScriptBuf::from_bytes(vec![OP_CHECKMULTISIG.to_u8(); 500])
            )],
        );

        // With no preceding OP_N, accurate P2SH counting also gives 500 * 20 * 4 = 40,000.
        let mut redeem = vec![OP_CHECKMULTISIG.to_u8(); 500];
        if let Some(opcode) = extra_redeem_opcode {
            redeem.push(opcode.to_u8());
        }
        let redeem = ScriptBuf::from_bytes(redeem);

        let mut script_sig = ScriptBuf::builder()
            .push_slice(PushBytesBuf::try_from(redeem.clone().into_bytes()).unwrap())
            .into_script();

        if !push_only {
            script_sig =
                ScriptBuf::from_bytes([&[OP_CHECKSIG.to_u8()], script_sig.as_bytes()].concat());
        }

        let spend = build_tx(
            vec![txin!(dummy_outpoint(), script_sig)],
            vec![txout!(0, ScriptBuf::new())],
        );
        let utxos = HashMap::from([(
            dummy_outpoint(),
            UtxoData {
                txout: txout!(0, ScriptBuf::new_p2sh(&redeem.script_hash())),
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        )]);
        Consensus::verify_block_transactions(
            0,
            LockTimeCutoff::Mtp(0),
            utxos,
            &[coinbase, spend],
            Amount::ZERO,
            false,
            flags,
        )
    }

    #[test]
    fn test_contextual_block_sigops_limit() {
        let flags = VERIFY_P2SH | VERIFY_WITNESS;

        // Coinbase legacy cost and the P2SH redeem-script cost are 40,000 each.
        assert_ok!(verify_p2sh_sigop_block(None, true, flags));

        // Exceeds the 80,000 cost limit by 4.
        match verify_p2sh_sigop_block(Some(OP_CHECKSIG), true, flags) {
            Err(BlockchainError::BlockValidation(BlockValidationErrors::TooManySigops)) => (),
            other => panic!("Expected TooManySigops, got: {other:?}"),
        }

        // P2SH sigops are flag-gated.
        assert_ok!(verify_p2sh_sigop_block(Some(OP_CHECKSIG), true, 0));
        // Core ignores the redeem script unless the entire scriptSig is push-only.
        assert_ok!(verify_p2sh_sigop_block(Some(OP_CHECKSIG), false, flags));

        let wpkh_spend = build_tx(vec![txin!(dummy_outpoint())], vec![]);
        let utxos = HashMap::from([(
            dummy_outpoint(),
            UtxoData {
                txout: txout!(0, ScriptBuf::new_p2wpkh(&bitcoin::WPubkeyHash::all_zeros())),
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        )]);
        // Enabling P2SH alone must not also enable witness accounting.
        assert_eq!(wpkh_spend.sigop_cost(&utxos, VERIFY_P2SH), 0);
        assert_eq!(wpkh_spend.sigop_cost(&utxos, flags), 1);
    }

    #[test]
    fn min_header_version_checks_each_height_on_its_own() {
        use bitcoin::params::Params;

        // Distinct heights, in the order regtest has them: BIP34 comes last
        let mut params = Params::new(Network::Regtest);
        params.bip66_height = 10;
        params.bip65_height = 20;
        params.bip34_height = 30;

        let min = Consensus::min_header_version;

        assert_eq!(min(&params, 9), i32::MIN);
        assert_eq!(min(&params, 10), 3);
        assert_eq!(min(&params, 19), 3);
        assert_eq!(min(&params, 20), 4);
        assert_eq!(min(&params, 30), 4);

        // And in the order mainnet has them: BIP34, BIP66, BIP65
        params.bip34_height = 10;
        params.bip66_height = 20;
        params.bip65_height = 30;
        assert_eq!(min(&params, 9), i32::MIN);
        assert_eq!(min(&params, 10), 2);
        assert_eq!(min(&params, 19), 2);
        assert_eq!(min(&params, 20), 3);
        assert_eq!(min(&params, 29), 3);
        assert_eq!(min(&params, 30), 4);
    }

    #[test]
    fn test_get_bip34_height() {
        let block = decode_block("./testdata/block_866342/raw.zst");

        assert_eq!(Consensus::get_bip34_height(&block), Some(866_342));
    }

    #[test]
    fn test_get_bip34_height_no_coinbase() {
        let mut block = decode_block("./testdata/block_866342/raw.zst");
        block.txdata.remove(0);

        assert_eq!(Consensus::get_bip34_height(&block), None);
    }

    #[test]
    fn test_get_bip34_height_empty_coinbase() {
        let mut block = decode_block("./testdata/block_866342/raw.zst");
        block.txdata = vec![Transaction {
            version: Version::ONE,
            lock_time: LockTime::ZERO,
            input: Vec::new(),
            output: Vec::new(),
        }];

        assert_eq!(Consensus::get_bip34_height(&block), None);
    }

    #[test]
    fn test_get_bip34_height_invalid_script() {
        let tx = Transaction {
            version: Version::ONE,
            lock_time: LockTime::ZERO,
            input: vec![TxIn {
                previous_output: OutPoint::null(),
                script_sig: ScriptBuf::from_bytes(vec![0x02, 0x01]),
                sequence: Sequence::MAX,
                witness: Witness::default(),
            }],
            output: Vec::new(),
        };

        let mut block = decode_block("./testdata/block_866342/raw.zst");
        block.txdata = vec![tx];

        assert_eq!(Consensus::get_bip34_height(&block), None);
    }

    #[test]
    fn test_get_bip34_height_non_push_instruction() {
        let tx = Transaction {
            version: Version::ONE,
            lock_time: LockTime::ZERO,
            input: vec![TxIn {
                previous_output: OutPoint::null(),
                script_sig: ScriptBuf::from_bytes(vec![]),
                sequence: Sequence::MAX,
                witness: Witness::default(),
            }],
            output: Vec::new(),
        };

        let mut block = decode_block("./testdata/block_866342/raw.zst");
        block.txdata = vec![tx];

        assert_eq!(Consensus::get_bip34_height(&block), None);
    }

    #[test]
    fn test_get_bip34_height_op_pushnum() {
        let test_cases = [
            OP_PUSHNUM_1,
            OP_PUSHNUM_2,
            OP_PUSHNUM_3,
            OP_PUSHNUM_4,
            OP_PUSHNUM_5,
            OP_PUSHNUM_6,
            OP_PUSHNUM_7,
            OP_PUSHNUM_8,
            OP_PUSHNUM_9,
            OP_PUSHNUM_10,
            OP_PUSHNUM_11,
            OP_PUSHNUM_12,
            OP_PUSHNUM_13,
            OP_PUSHNUM_14,
            OP_PUSHNUM_15,
            OP_PUSHNUM_16,
        ];

        for (expected_height, opcode) in (1..).zip(test_cases.iter()) {
            let tx = Transaction {
                version: Version::ONE,
                lock_time: LockTime::ZERO,
                input: vec![TxIn {
                    previous_output: OutPoint::null(),
                    script_sig: ScriptBuf::from_bytes(vec![opcode.to_u8()]),
                    sequence: Sequence::MAX,
                    witness: Witness::default(),
                }],
                output: Vec::new(),
            };

            let mut block = decode_block("./testdata/block_866342/raw.zst");
            block.txdata = vec![tx];

            assert_eq!(
                Consensus::get_bip34_height(&block),
                Some(expected_height),
                "opcode {:?}",
                opcode
            );
        }
    }

    #[test]
    fn test_validate_script_size() {
        use bitcoin::hashes::Hash;
        let dummy_txid = Txid::all_zeros;

        // Generate a script larger than 10,000 bytes (e.g., 10,001 bytes)
        let large_script = ScriptBuf::from_hex(&format!("{:0>20002}", "")).unwrap();
        assert_eq!(large_script.len(), 10_001);

        let small_script =
            ScriptBuf::from_hex("76a9149206a30c09cc853bb03bd917a4f9f29b089c1bc788ac").unwrap();

        assert_ok!(Consensus::validate_script_size(&small_script, dummy_txid));
        assert_err!(Consensus::validate_script_size(&large_script, dummy_txid));
    }

    #[test]
    fn test_validate_coinbase() {
        let valid_one = coinbase(true);
        let invalid_one = coinbase(false);
        // The case that should be valid
        assert_ok!(Consensus::verify_coinbase(&valid_one));
        // Invalid coinbase script
        assert_eq!(
            Consensus::verify_coinbase(&invalid_one)
                .unwrap_err()
                .error
                .to_string(),
            "Invalid coinbase: \"Invalid ScriptSig size\""
        );
    }

    #[test]
    fn test_coinbase_maturity() {
        // Helper function to test coinbase spending
        // Requires the coinbase tx to have the relevant output at vout=0, and be spent at vin=0
        fn test_case(
            coinbase_tx: &Transaction,
            spending_tx: &Transaction,
            expected_coinbase: &str,
            expected_spending: &str,
            heights: (u32, u32),
            expected_ok: bool,
        ) {
            let (creation_height, spending_height) = heights;

            assert_eq!(coinbase_tx.compute_txid().to_string(), expected_coinbase);
            assert_eq!(spending_tx.compute_txid().to_string(), expected_spending);
            assert_ok!(Consensus::verify_coinbase(coinbase_tx));

            let mut utxos = HashMap::new();
            utxos.insert(
                spending_tx.input[0].previous_output,
                UtxoData {
                    txout: coinbase_tx.output[0].clone(),
                    is_coinbase: true,
                    creation_height,
                    creation_time: 0, // Use a dummy time
                },
            );

            let spend_result = Consensus::verify_transaction(
                spending_tx,
                &mut utxos,
                spending_height,
                LockTimeCutoff::Mtp(0),
                true,
                0,
            );

            if expected_ok {
                assert_ok!(spend_result);
            } else {
                match spend_result.unwrap_err() {
                    BlockchainError::TransactionError(inner) => {
                        let txid = || spending_tx.compute_txid();
                        assert_eq!(inner, tx_err!(txid, CoinbaseNotMatured));
                    }
                    e => panic!("Expected a TransactionError, but got: {e:?}"),
                }
            }
        }

        // The first ever coinbase coins to be spent 101 blocks later are from this coinbase P2PK
        // output (bd4d7b0bf9341e575ab7f17b3e3187b70635fd2b99e0dc24d4c3f55e9e358115:0)
        let coinbase_74_547 = deserialize_hex("01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff080418ba001c02c205ffffffff0100f2052a010000004341040e6d9c4cea77c12fab14f4ef5a7713ed50a5c847e4060ae513ea672427babf878ee2b88a0f515157b39b706b1c799cdc42edac2554b205a6e61bf4bcc8ca595aac00000000").unwrap();
        let spending_tx = deserialize_hex("01000000011581359e5ef5c3d424dce0992bfd3506b787313e7bf1b75a571e34f90b7b4dbd0000000049483045022100a0bba3f5731b0d89af8a4fa9f20ccdd89a0758b9eee909db1f8a3eb55d8c907c02201e52ff6abc5c88c09f48dcd40a44beb25f6715aac01ab1e3b9b3e12b2509ab4c01ffffffff0100f2052a010000001976a914ee3a639d407116b0debb484f0335144d794f57e188ac00000000").unwrap();

        test_case(
            &coinbase_74_547,
            &spending_tx,
            // The expected txids
            "bd4d7b0bf9341e575ab7f17b3e3187b70635fd2b99e0dc24d4c3f55e9e358115",
            "315b8651901195deed71f830cb37f33b23eab9c524bd2f2cca32d5b7273a3528",
            // Creation and spending heights
            (74_547, 74_648),
            true,
        );

        // This is the 11th time a coinbase output was spent just 100 blocks later (the very first
        // case ever was 223ccdd55e625d4a82d616d3fbdcded0c47f237360098334430242c2262ac6ee:4)
        let coinbase_232_709 = deserialize_hex("01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff2703058d03062f503253482f04a9357651086007873a080000020d3430363638332f736c7573682f0000000001cbef8f96000000001976a914e285a29e0704004d4e95dbb7c57a98563d9fb2eb88ac00000000").unwrap();
        let spending_tx = deserialize_hex("01000000014c901737cca754ad3d0c96fb3e8523d8b00380babf3c20d35779316392b40767000000006a473044022026f8b003ce423ba36fd95f48d3bf297dfb37cd5533a635b76a1f47c76c30e99402205113058dfc25f821905d4ba26a05e870722fb0877e1406605a857f1d71ea13f5012102c37e0f2966c6f154fd43dc45fc3b5fcfdd2d85ed3c95961d6d07a60409e6e4c1ffffffff02cbf68c01000000001976a9145c0727387071c75451b500aacd7077744d6dfbea88ac80626a94000000001976a914e1c9b052561cf0a1da9ee3175df7d5a2d7ff7dd488ac00000000").unwrap();

        test_case(
            &coinbase_232_709,
            &spending_tx,
            "6707b49263317957d3203cbfba8003b0d823853efb960c3dad54a7cc3717904c",
            "0a5672eecf25f809d11053d7dc9098d8db3c98387d51052b499a4c79eef41b61",
            (232_709, 232_809), // Spent just at block n + 100
            true,
        );

        // These coins couldn't be spent at the previous block (not matured)
        test_case(
            &coinbase_232_709,
            &spending_tx,
            "6707b49263317957d3203cbfba8003b0d823853efb960c3dad54a7cc3717904c",
            "0a5672eecf25f809d11053d7dc9098d8db3c98387d51052b499a4c79eef41b61",
            (232_709, 232_808), // Spent at block n + 99
            false,
        );
    }

    #[test]
    fn test_relative_locktime() {
        let outpoint = dummy_outpoint();
        let tx = build_tx(
            vec![txin!(outpoint, ScriptBuf::new(), Sequence::from_height(10))],
            vec![txout!(1, ScriptBuf::new())],
        );

        let mut utxos = HashMap::new();
        utxos.insert(
            outpoint,
            UtxoData {
                txout: txout!(1, ScriptBuf::new()),
                is_coinbase: false,
                creation_height: 100,
                creation_time: 0,
            },
        );

        // 10 blocks have passed since creation: the relative lock-time is satisfied
        // (script verification is skipped since this test only exercises BIP68, and the
        // dummy scripts here aren't valid to evaluate)
        assert_ok!(Consensus::verify_transaction(
            &tx,
            &mut utxos.clone(),
            110,
            LockTimeCutoff::Mtp(0),
            false,
            0
        ));

        // Only 5 blocks have passed: the relative lock-time is not satisfied
        let txid = || tx.compute_txid();
        match Consensus::verify_transaction(&tx, &mut utxos, 105, LockTimeCutoff::Mtp(0), false, 0)
        {
            Err(BlockchainError::TransactionError(e)) => {
                assert_eq!(e, tx_err!(txid, BadRelativeLockTime));
            }
            other => panic!("Expected a TransactionError, but got: {other:?}"),
        }
    }

    #[test]
    fn test_relative_locktime_boundaries() {
        let sat = |lock: Sequence, elapsed: u32, creation_time: u32, mtp: u32| {
            LockTimeCutoff::Mtp(mtp).relative_locktime_satisfied(
                lock.to_relative_lock_time().unwrap(),
                elapsed,
                creation_time,
            )
        };

        // Height locks: satisfied once `elapsed >= value`, including the largest value
        // (65535) and elapsed counts past `u16::MAX`.
        let max_height = Sequence::from_height(u16::MAX);
        assert!(!sat(max_height, 65_534, 0, 0));
        assert!(sat(max_height, 65_535, 0, 0));
        assert!(sat(max_height, 200_000, 0, 0));
        assert!(sat(Sequence::from_height(0), 0, 0, 0));

        // Time locks: satisfied once `(mtp - creation_time) / 512 >= value`.
        let lock = Sequence::from_512_second_intervals(3);
        assert!(!sat(lock, 0, 1_000, 1_000 + 512 * 3 - 1));
        assert!(sat(lock, 0, 1_000, 1_000 + 512 * 3));

        let max_time = Sequence::from_512_second_intervals(u16::MAX);
        assert!(!sat(max_time, 0, 0, 512 * 65_535 - 1));
        assert!(sat(max_time, 0, 0, 512 * 65_535));
        assert!(sat(max_time, 0, 0, u32::MAX));

        // A creation time past the cutoff counts as zero intervals elapsed.
        assert!(!sat(lock, 0, 5_000, 1_000));
    }

    #[test]
    fn test_relative_locktime_not_enforced_before_csv_activation() {
        // Same as `test_relative_locktime`'s not-satisfied case (only 5 of the required 10
        // blocks have passed), but with `bip68_active = false`: before CSV activation,
        // `nSequence` doesn't carry relative lock-time semantics, so this must pass.
        let outpoint = dummy_outpoint();
        let tx = build_tx(
            vec![txin!(outpoint, ScriptBuf::new(), Sequence::from_height(10))],
            vec![txout!(1, ScriptBuf::new())],
        );

        let mut utxos = HashMap::new();
        utxos.insert(
            outpoint,
            UtxoData {
                txout: txout!(1, ScriptBuf::new()),
                is_coinbase: false,
                creation_height: 100,
                creation_time: 0,
            },
        );

        assert_ok!(Consensus::verify_transaction(
            &tx,
            &mut utxos,
            105,
            LockTimeCutoff::HeaderTime(0),
            false,
            0
        ));
    }

    #[test]
    #[cfg(feature = "bitcoinkernel")]
    fn script_verified_transaction_consumes_inputs() {
        // Transaction extracted from https://learnmeabitcoin.com/explorer/tx/0094492b6f010a5e39c2aacc97396ce9b6082dc733a7b4151ccdbd580f789278
        // Mock data for testing

        let mut utxos = HashMap::new();
        let tx: Transaction = deserialize_hex("0100000001bd597773d03dcf6e22ba832f2387152c9ab69d250a8d86792bdfeb690764af5b010000006c493046022100841d4f503f44dd6cef8781270e7260db73d0e3c26c4f1eea61d008760000b01e022100bc2675b8598773984bcf0bb1a7cad054c649e8a34cb522a118b072a453de1bf6012102de023224486b81d3761edcd32cedda7cbb30a4263e666c87607883197c914022ffffffff021ee16700000000001976a9144883bb595608dcfe882aea5f7c579ef107a4fb5b88ac52a0aa00000000001976a914782231de72adb5c9df7367ab0c21c7b44bbd743188ac00000000").unwrap();
        let txid = || tx.compute_txid();

        assert_eq!(tx.input.len(), 1, "We only spend one utxo in this tx");
        let outpoint = tx.input[0].previous_output;

        let output_script =
            ScriptBuf::from_hex("76a9149206a30c09cc853bb03bd917a4f9f29b089c1bc788ac").unwrap();

        utxos.insert(
            outpoint,
            UtxoData {
                txout: txout!(18000000, output_script),
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        );
        let flags = bitcoinkernel::VERIFY_P2SH;
        Consensus::verify_transaction(&tx, &mut utxos, 0, LockTimeCutoff::Mtp(0), true, flags)
            .expect("Transaction should be valid");

        // Script verification uses the transaction-local UTXOs, while the block-wide map retains
        // only outputs available to later transactions.
        assert!(utxos.is_empty(), "UTXO should be consumed");

        // Trying to verify again with an empty UTXO map must fail with this error
        let expected = tx_err!(txid, UtxoNotFound, outpoint);

        match Consensus::verify_transaction(&tx, &mut utxos, 0, LockTimeCutoff::Mtp(0), true, flags)
        {
            Err(BlockchainError::TransactionError(e)) => assert_eq!(e, expected),
            other => panic!("Expected TransactionError, got: {other:?}"),
        }
    }

    #[test]
    fn rejects_cross_transaction_double_spend_without_script_checks() {
        let outpoint = dummy_outpoint();
        let mut utxos = HashMap::from([(
            outpoint,
            UtxoData {
                txout: txout!(1, ScriptBuf::new()),
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        )]);

        let first = build_tx(vec![txin!(outpoint)], vec![txout!(1, ScriptBuf::new())]);
        let second = build_tx(vec![txin!(outpoint)], vec![txout!(0, ScriptBuf::new())]);

        // Block validation carries this scratch map from one transaction to the next, including
        // when script checks are skipped during AssumeValid validation.
        Consensus::verify_transaction(&first, &mut utxos, 0, LockTimeCutoff::Mtp(0), false, 0)
            .expect("first spend should be valid");
        assert!(utxos.is_empty(), "spent input must leave the UTXO map");

        // Trying to verify again with an empty UTXO map must fail with this error
        let expected = tx_err!(|| second.compute_txid(), UtxoNotFound, outpoint);

        match Consensus::verify_transaction(
            &second,
            &mut utxos,
            0,
            LockTimeCutoff::Mtp(0),
            false,
            0,
        ) {
            Err(BlockchainError::TransactionError(e)) => assert_eq!(e, expected),
            other => panic!("Expected TransactionError, got: {other:?}"),
        }
    }

    #[test]
    fn test_output_value_overflow() {
        let ins = vec![txin!(dummy_outpoint())];
        let outs = vec![
            txout!(u64::MAX, ScriptBuf::new()),
            txout!(1, ScriptBuf::new()),
        ];
        let tx = build_tx(ins, outs);

        match Consensus::check_transaction_context_free(&tx) {
            Err(BlockchainError::BlockValidation(BlockValidationErrors::TooManyCoins)) => (),
            other => panic!("Expected TooManyCoins, got: {other:?}"),
        }
    }

    #[test]
    fn test_duplicate_inputs_rejected() {
        let outpoint = dummy_outpoint();
        let outpoint2 = OutPoint {
            txid: Txid::all_zeros(),
            vout: 1,
        };

        // 2-input fast path
        let tx = build_tx(
            vec![txin!(outpoint), txin!(outpoint)],
            vec![txout!(0, ScriptBuf::new())],
        );

        assert!(matches!(
            Consensus::check_transaction_context_free(&tx),
            Err(BlockchainError::TransactionError(TransactionError {
                error: BlockValidationErrors::DuplicateInput,
                ..
            }))
        ));

        // 3+-input HashSet path
        let tx = build_tx(
            vec![txin!(outpoint), txin!(outpoint2), txin!(outpoint)],
            vec![txout!(0, ScriptBuf::new())],
        );

        assert!(matches!(
            Consensus::check_transaction_context_free(&tx),
            Err(BlockchainError::TransactionError(TransactionError {
                error: BlockValidationErrors::DuplicateInput,
                ..
            }))
        ));
    }

    #[test]
    fn test_input_value_above_max_money() {
        let outpoint = dummy_outpoint();

        let excess_money = (Amount::MAX_MONEY + Amount::ONE_SAT).to_sat();
        assert_eq!(excess_money, 100_000_000 * 21_000_000 + 1); // sanity check

        let mut utxos = HashMap::new();
        utxos.insert(
            outpoint,
            UtxoData {
                txout: txout!(excess_money, ScriptBuf::new()),
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        );

        let tx = build_tx(vec![txin!(outpoint)], vec![txout!(1, ScriptBuf::new())]);

        match Consensus::verify_transaction(&tx, &mut utxos, 0, LockTimeCutoff::Mtp(0), false, 0) {
            Err(BlockchainError::BlockValidation(BlockValidationErrors::TooManyCoins)) => (),
            other => panic!("Expected TooManyCoins, got: {other:?}"),
        }
    }

    #[test]
    fn test_total_out_value() {
        let tx: Transaction = deserialize_hex("010000000001018723232750a7a1ec07f650535a9f5d1ccbfdb311919dd7e58d04b61460acb3761600000000fdffffff0310aa0200000000001600144a36b0334c4f32fb7cdc0dbceaae0d61dd08db32f9bb08000000000016001497e7645f99db8913ae7eb08f06a8b735ef97bcd1df61040200000000220020099ee9d3c6fb2d278ab0b602db3dca4eef0a09368ab472dabe7b0df599b92e490400473044022003d0e0fb7ed7723e65bae57ad848f0efacd96eaa97d5fc789ebd19eb84a39dfa022044f58aa40845017779260a827583bb88e8065fb582222588513ce135a614849a014730440220501c20145b38d50abe25ef4719b447cc58075ee0c2e7a701abdc7a9e78d9752402206d64a8790010fa4a27ecf27473eb4f8195e1f6e28583a073c56dc58d577652ad01695221038aa0f2da0ba95cc2b75ccb7e8492a7fb74fe74f60fe90983b4b7f3ddc109088c210235df4fc22cf11f810b1fe3d98f53bb21252add45b9062f4df8a52b07d377a61f2103b65ac7a33844ecdcdef741afee2b009432fa2fc486af4d5155c12d0cf122158253ae00000000").unwrap();
        let expected_txid =
            Txid::from_str("28b5daa19149e892000bef5d1f53fdb8e366a6c7da2b10cd6f9d4ff4a33c667d")
                .unwrap();

        assert_eq!(tx.compute_txid(), expected_txid, "real tx mined at 936,305");

        let total_outs = Consensus::total_out_value(&tx).unwrap();
        assert_eq!(total_outs, Amount::from_sat(34_588_648));
    }

    // Test cases for Bitcoin script limits in the format <spending_tx>:<prevout>.
    #[cfg(feature = "bitcoinkernel")]
    fn create_case(case: &str) -> (Transaction, HashMap<OutPoint, UtxoData>) {
        let Some((spending, prevout)) = case.split_once(':') else {
            panic!("Invalid case: {case}");
        };

        let spending_tx: Transaction = deserialize_hex(spending).unwrap();
        let txout: bitcoin::TxOut = deserialize_hex(prevout).unwrap();

        let mut utxos = HashMap::new();
        utxos.insert(
            spending_tx.input[0].previous_output,
            UtxoData {
                txout,
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        );

        (spending_tx, utxos)
    }

    #[cfg(feature = "bitcoinkernel")]
    #[test]
    fn test_transaction_validation_legacy() {
        let expected = [false, true, false, false, true, false, false];
        let mut valid = expected.into_iter();

        for case in TX_VALIDATION_CASES_LEGACY.iter() {
            let (transaction, mut utxos) = create_case(case);
            let dummy_height = 0;

            let result = Consensus::verify_transaction(
                &transaction,
                &mut utxos,
                dummy_height,
                LockTimeCutoff::Mtp(0),
                true,
                bitcoinkernel::VERIFY_ALL_PRE_TAPROOT,
            );

            let expected = valid.next().unwrap();
            assert_eq!(result.is_ok(), expected, "{case} {result:?}");
        }
    }

    pub fn true_script() -> ScriptBuf {
        let mut script = ScriptBuf::default();
        script.push_opcode(OP_TRUE);
        script
    }

    pub fn oversized_script() -> ScriptBuf {
        let mut script = ScriptBuf::default();
        for _ in 0..MAX_SCRIPT_SIZE {
            script.push_opcode(OP_NOP);
        }
        script.push_opcode(OP_TRUE);
        script
    }

    #[test]
    // Bitcoin Consensus rules dictate that a scriptPubKey that's more than 10_000 bytes long
    // won't be spendable. However, such an output **can** be created. We only check those
    // sizes when it gets spent.
    //
    // This test creates an over-sized script, make sure that transaction containing it is valid.
    // Then we try to spend this output, and verify if this causes an error.
    fn test_spending_script_too_big() {
        let outpoint = dummy_outpoint();
        let flags = 0;
        let dummy_height = 0;

        let mut utxos = HashMap::new();
        utxos.insert(
            outpoint,
            UtxoData {
                txout: txout!(0, true_script()),
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        );

        // 1. Build a valid transaction that produces an oversized, unspendable output.
        let dummy_in = txin!(outpoint);
        let oversized_out = txout!(0, oversized_script());
        let tx_with_oversized = build_tx(vec![dummy_in], vec![oversized_out.clone()]);

        Consensus::verify_transaction(
            &tx_with_oversized,
            &mut utxos,
            dummy_height,
            LockTimeCutoff::Mtp(0),
            false,
            flags,
        )
        .unwrap();

        // 2. Register the oversized output as an available UTXO.
        let prevout = OutPoint::new(tx_with_oversized.compute_txid(), 0);
        utxos.insert(
            prevout,
            UtxoData {
                txout: oversized_out,
                is_coinbase: false,
                creation_height: 0,
                creation_time: 0,
            },
        );

        // 3. Attempt to spend the oversized output.
        let spending_in = txin!(prevout);
        let spending_tx = build_tx(vec![spending_in], vec![txout!(0, true_script())]);
        let err = Consensus::verify_transaction(
            &spending_tx,
            &mut utxos,
            dummy_height,
            LockTimeCutoff::Mtp(0),
            false,
            flags,
        )
        .unwrap_err();

        // Check that the error is exactly what we expect.
        match err {
            BlockchainError::TransactionError(inner) => {
                assert_eq!(inner, tx_err!(|| spending_tx.compute_txid(), ScriptError));
            }
            e => panic!("Expected a TransactionError, but got: {e:?}"),
        }
    }

    /// The mainnet blocks up to height 175. At height 9 we find the first ever spent `TxOut`,
    /// which is spent at height 170. These two blocks are especially useful for testing.
    fn read_blocks_txt() -> Vec<Block> {
        include_str!("../../testdata/mainnet_blocks.txt")
            .lines()
            .map(|b| deserialize_hex(b).unwrap())
            .collect()
    }

    #[test]
    fn swift_sync_full_real_spend_authenticates_all_undo_fields() {
        let consensus = Consensus::from(Network::Bitcoin);
        let blocks = read_blocks_txt();
        let salt = SipHashKeys::new(1, 2, 3, 4);
        let created = &blocks[9].txdata[0];
        let outpoint = OutPoint::new(created.compute_txid(), 0);
        let creation = consensus
            .process_block_swiftsync_full(
                &blocks[9],
                9,
                &HashSet::new(),
                &salt,
                HashMap::new(),
                LockTimeCutoff::HeaderTime(blocks[9].header.time),
            )
            .unwrap();
        let unspent = HashSet::from([0, 1, 2]);

        // Each corrupted field still passes this block's local transaction checks.
        // Authentication comes from cancellation against the actual creating output.
        for corruption in 0..5 {
            let mut utxo = UtxoData {
                txout: created.output[0].clone(),
                creation_height: 9,
                creation_time: 0,
                is_coinbase: true,
            };
            match corruption {
                0 => {}
                1 => utxo.txout.value += Amount::ONE_SAT,
                2 => utxo.creation_height = 8,
                3 => utxo.is_coinbase = false,
                4 => utxo.txout.script_pubkey = true_script(),
                _ => unreachable!(),
            }
            let spent = consensus
                .process_block_swiftsync_full(
                    &blocks[170],
                    170,
                    &unspent,
                    &salt,
                    HashMap::from([(outpoint, utxo)]),
                    LockTimeCutoff::HeaderTime(blocks[170].header.time),
                )
                .unwrap();
            assert_eq!(
                (creation.aggregator_delta + spent.aggregator_delta).is_zero(),
                corruption == 0,
                "undo field corruption {corruption} must not cancel",
            );
            let assumed = consensus
                .process_block_swiftsync(&blocks[170], 170, &unspent, &salt)
                .unwrap();
            assert_eq!(spent.unspent_amount, assumed.unspent_amount);
            assert_eq!(spent.utreexo_adds, assumed.utreexo_adds);
        }
    }

    fn full_same_block_fixture() -> (Block, HashMap<OutPoint, UtxoData>) {
        let (mut transactions, mut inputs) = same_block_spend_fixture();
        for tx in &mut transactions {
            tx.output[0].script_pubkey = true_script();
        }
        transactions[2].input[0].previous_output = OutPoint::new(transactions[1].compute_txid(), 0);
        for utxo in inputs.values_mut() {
            utxo.txout.script_pubkey = true_script();
        }
        let mut block = genesis_block(Network::Bitcoin);
        block.txdata = transactions;
        block.header.merkle_root = block.compute_merkle_root().unwrap();
        (block, inputs)
    }

    #[test]
    fn swift_sync_full_same_block_spends_cancel_actual_outputs() {
        let consensus = Consensus::from(Network::Bitcoin);
        let salt = SipHashKeys::new(11, 22, 33, 44);
        let (block, mut inputs) = full_same_block_fixture();
        let (external, utxo) = inputs.iter().next().unwrap();
        let mut expected = SwiftSyncAgg::zero();
        expected.add_utxo(&salt, external, &utxo.txout, 1, false);
        // A peer-provided same-block entry cannot override the actual output or make
        // it available before the creating transaction validates.
        inputs.insert(
            block.txdata[2].input[0].previous_output,
            UtxoData {
                txout: txout!(999, ScriptBuf::new()),
                creation_height: 1,
                creation_time: 0,
                is_coinbase: true,
            },
        );
        let delta = consensus
            .process_block_swiftsync_full(
                &block,
                2,
                &HashSet::from([0, 2]),
                &salt,
                inputs,
                LockTimeCutoff::HeaderTime(block.header.time),
            )
            .unwrap();
        assert!((expected + delta.aggregator_delta).is_zero());
        assert_eq!(delta.unspent_amount, Amount::from_sat(150));
        assert_eq!(delta.utreexo_adds.len(), 2);
        assert!(
            delta
                .utreexo_adds
                .iter()
                .all(|hash| matches!(hash, BitcoinNodeHash::Some(_)))
        );
    }

    #[test]
    fn swift_sync_full_rejects_forward_and_duplicate_spends() {
        let consensus = Consensus::from(Network::Bitcoin);
        let salt = SipHashKeys::new(11, 22, 33, 44);
        for forward in [true, false] {
            let (mut block, inputs) = full_same_block_fixture();
            if forward {
                block.txdata.swap(1, 2);
            } else {
                let mut duplicate = block.txdata[2].clone();
                duplicate.output[0].value = Amount::from_sat(99);
                block.txdata.push(duplicate);
            }
            block.header.merkle_root = block.compute_merkle_root().unwrap();
            let error = consensus
                .process_block_swiftsync_full(
                    &block,
                    2,
                    &HashSet::new(),
                    &salt,
                    inputs,
                    LockTimeCutoff::HeaderTime(block.header.time),
                )
                .unwrap_err();
            assert!(matches!(
                error,
                BlockchainError::TransactionError(TransactionError {
                    error: BlockValidationErrors::UtxoNotFound(_),
                    ..
                })
            ));
        }
    }

    #[cfg(feature = "bitcoinkernel")]
    #[test]
    fn swift_sync_full_rejects_invalid_scripts() {
        let consensus = Consensus::from(Network::Bitcoin);
        let (block, mut inputs) = full_same_block_fixture();
        for utxo in inputs.values_mut() {
            utxo.txout.script_pubkey = ScriptBuf::from_bytes(vec![0]);
        }
        let error = consensus
            .process_block_swiftsync_full(
                &block,
                2,
                &HashSet::new(),
                &SipHashKeys::new(1, 2, 3, 4),
                inputs,
                LockTimeCutoff::HeaderTime(block.header.time),
            )
            .unwrap_err();
        assert!(matches!(
            error,
            BlockchainError::TransactionError(TransactionError {
                error: BlockValidationErrors::ScriptValidationError(_),
                ..
            })
        ));
    }

    #[test]
    fn test_swift_sync_unspent_amount_saturates() {
        let consensus = Consensus::from(Network::Bitcoin);
        let salt = SipHashKeys::default();

        for (script, unspent_indexes) in [
            (ScriptBuf::new_op_return([]), HashSet::new()),
            (ScriptBuf::new(), (0..=8_785).collect()),
        ] {
            let mut block = genesis_block(Network::Bitcoin);
            block.txdata[0].output[0].value = Amount::ZERO;

            // Individually valid output amounts can overflow their block-wide sum
            for vout in 0..8_785 {
                block.txdata.push(build_tx(
                    vec![txin!(OutPoint::new(Txid::all_zeros(), vout))],
                    vec![txout!(Amount::MAX_MONEY.to_sat(), script.clone())],
                ));
            }
            block.header.merkle_root = block.compute_merkle_root().unwrap();
            assert!(block.weight() <= Weight::MAX_BLOCK);

            let processed = consensus
                .process_block_swiftsync(&block, 1, &unspent_indexes, &salt)
                .expect("overflow must remain available for the final supply check");

            assert_eq!(
                processed.unspent_amount,
                Amount::MAX,
                "overflow must saturate so the final supply check rejects it",
            );
        }
    }

    #[test]
    fn test_swift_sync_agg_blocks() {
        let consensus = Consensus::from(Network::Bitcoin);
        let mainnet_blocks = read_blocks_txt();
        assert_eq!(mainnet_blocks.len(), 176);
        // All blocks except 9 and 170 just have a single, unspent TxOut
        let default_unspent_idx = HashSet::from_iter(vec![0]);

        let mut rng = UnwrapErr(SysRng);
        let salt = SipHashKeys::new(
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        );

        let mut supply = Amount::ZERO;
        let mut agg = SwiftSyncAgg::zero();
        for (i, block) in mainnet_blocks.iter().enumerate().skip(1) {
            match i {
                // We add the only TxOut in this block to the aggregator (spent later).
                9 => {
                    let unspent_indexes = &HashSet::new();
                    let processed = consensus
                        .process_block_swiftsync(block, 9, unspent_indexes, &salt)
                        .unwrap();
                    let agg_blk_9 = processed.aggregator_delta;

                    assert!(!agg_blk_9.is_zero(), "block aggregator shouldn't be zero");
                    assert!(agg.is_zero());
                    agg += agg_blk_9;
                    assert!(!agg.is_zero());

                    supply += processed.unspent_amount;
                }
                // This block spends the TxOut that was added to the aggregator in block 9.
                170 => {
                    let unspent_indexes = &HashSet::from_iter(vec![0, 1, 2]);
                    let processed = consensus
                        .process_block_swiftsync(block, 170, unspent_indexes, &salt)
                        .unwrap();
                    let agg_blk_170 = processed.aggregator_delta;

                    assert!(!agg_blk_170.is_zero(), "block aggregator shouldn't be zero");
                    assert!(!agg.is_zero(), "global aggregator shouldn't be zero");
                    agg += agg_blk_170;
                    assert!(agg.is_zero(), "aggregators should cancel out to zero");

                    supply += processed.unspent_amount;
                }
                i => {
                    let unspent_indexes = &default_unspent_idx;
                    let processed = consensus
                        .process_block_swiftsync(block, i as u32, unspent_indexes, &salt)
                        .unwrap();
                    let agg_i = processed.aggregator_delta;

                    assert!(agg_i.is_zero());
                    agg += agg_i;

                    if i < 9 {
                        assert!(agg.is_zero(), "we don't have TxOuts, agg should be zero");
                    } else if i < 170 {
                        assert!(
                            !agg.is_zero(),
                            "we added TxOut from block 9, agg should be non-zero"
                        );
                    } else {
                        assert!(
                            agg.is_zero(),
                            "we remove the element after finding the input, agg should be zero"
                        );
                    }
                    supply += processed.unspent_amount;
                }
            }
        }

        // After the first 175 non-genesis blocks, the supply was 175 * 50 BTC
        assert_eq!(supply, Amount::ONE_BTC * 50 * 175);
        assert_eq!(supply, consensus.max_supply_at_height(175));

        // Repeat the check using only the relevant blocks
        let block_9 = &mainnet_blocks[9];
        let block_170 = &mainnet_blocks[170];

        let processed_9 = consensus
            .process_block_swiftsync(block_9, 9, &HashSet::new(), &salt)
            .unwrap();
        let processed_170 = consensus
            .process_block_swiftsync(block_170, 170, &HashSet::from_iter(vec![0, 1, 2]), &salt)
            .unwrap();
        let agg_9 = processed_9.aggregator_delta;
        let agg_170 = processed_170.aggregator_delta;

        assert!(!agg_9.is_zero(), "block aggregator shouldn't be zero");
        assert!(!agg_170.is_zero(), "block aggregator shouldn't be zero");

        let agg = agg_9 + agg_170;
        assert!(agg.is_zero(), "aggregators should cancel out to zero");
    }

    #[test]
    fn test_swift_sync_agg_shuffled() {
        let mut rng = StdRng::seed_from_u64(0xdefecade);
        let salt = SipHashKeys::new(
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        );

        // Generate a set of random unique OutPoints
        const N: usize = 1_000;
        let mut set: HashSet<OutPoint> = HashSet::with_capacity(N);

        while set.len() < N {
            let mut txid_bytes = [0u8; 32];
            rng.fill_bytes(&mut txid_bytes);

            let txid = Txid::from_byte_array(txid_bytes);
            let vout = rng.next_u32() % 64;

            set.insert(OutPoint::new(txid, vout));
        }

        let mut add_order: Vec<OutPoint> = set.iter().copied().collect();
        let mut remove_order = add_order.clone();
        // Shuffle the orders of the two identical sets
        add_order.shuffle(&mut rng);
        remove_order.shuffle(&mut rng);

        let mut agg = SwiftSyncAgg::zero();

        // We can remove before adding, or vice versa
        for op in &remove_order {
            agg.remove(&salt, op);
            assert!(!agg.is_zero(), "not zero while removing");
        }

        for (i, op) in add_order.iter().enumerate() {
            agg.add(&salt, op);
            if i != 999 {
                assert!(!agg.is_zero(), "not zero while adding");
            }
        }

        assert!(agg.is_zero(), "zero at the end");
    }

    #[test]
    fn swift_sync_full_midstate_matches_individual_commitments() {
        let salt = SipHashKeys::new(1, 2, 3, 4);
        let txid = Txid::from_byte_array([0x42; 32]);
        let midstate = TxidHashMidstate::new(&salt, txid.as_byte_array());
        let mut aggregate = SwiftSyncAgg::zero();
        for vout in 0..16 {
            let txout = txout!(
                u64::from(vout),
                ScriptBuf::from_bytes(vec![0x51; vout as usize])
            );
            aggregate.add_utxo_with_vout(midstate.clone(), vout, &txout, (42 << 1) | 1);
            aggregate.remove_utxo(&salt, &OutPoint::new(txid, vout), &txout, 42, true);
            assert!(aggregate.is_zero());
        }
    }

    #[test]
    fn test_swift_sync_hash_midstate() {
        let mut rng = UnwrapErr(SysRng);

        for _ in 0..10_000 {
            let keys = SipHashKeys::new(
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
                rng.next_u64(),
            );

            let mut arr = [0u8; 32];
            rng.fill_bytes(&mut arr);
            let txid = Txid::from_byte_array(arr);
            let vout = rng.next_u32();

            let outpoint = OutPoint::new(txid, vout);
            let expected = SwiftSyncAgg::hash_outpoint(&keys, &outpoint);

            let mid = TxidHashMidstate::new(&keys, txid.as_byte_array());
            let got = mid.clone().finalize_with_vout(vout); // clone to match real code behavior

            assert_eq!(got, expected);
        }
    }

    #[test]
    fn test_max_supply_at_height() {
        let consensus = Consensus::from(Network::Bitcoin);
        assert_eq!(consensus.parameters.subsidy_halving_interval.get(), 210_000);

        let subsidy_0 = consensus.get_subsidy(0);
        let subsidy_1 = consensus.get_subsidy(210_000);
        let subsidy_2 = consensus.get_subsidy(420_000);
        let full_epoch_0 = subsidy_0 * 209_999; // No coinbase
        let full_epoch_1 = subsidy_1 * 210_000;

        assert_eq!(consensus.max_supply_at_height(0), Amount::from_sat(0));
        assert_eq!(consensus.max_supply_at_height(1), subsidy_0);
        assert_eq!(consensus.max_supply_at_height(209_999), full_epoch_0);
        assert_eq!(
            consensus.max_supply_at_height(210_000),
            full_epoch_0 + subsidy_1
        );
        assert_eq!(
            consensus.max_supply_at_height(310_006),
            full_epoch_0 + subsidy_1 * 100_007,
        );
        assert_eq!(
            consensus.max_supply_at_height(310_007),
            full_epoch_0 + subsidy_1 * 100_008,
        );
        assert_eq!(
            consensus.max_supply_at_height(420_001),
            full_epoch_0 + full_epoch_1 + (subsidy_2 * 2),
        );

        let mut max_coins = Amount::ZERO;
        for epoch in 0..=64 {
            // Last height in this halving epoch
            let height = (epoch + 1) * 210_000 - 1;
            let subsidy = consensus.get_subsidy(height);
            let blocks = match epoch {
                0 => 209_999,
                _ => 210_000,
            };
            max_coins += subsidy * blocks;
            assert_eq!(consensus.max_supply_at_height(height), max_coins);
        }

        assert_eq!(consensus.max_supply_at_height(13_440_000), max_coins);
        assert_eq!(consensus.max_supply_at_height(13_440_001), max_coins);
        assert_eq!(consensus.max_supply_at_height(13_444_444), max_coins);
        assert_eq!(consensus.max_supply_at_height(1_300_440_000), max_coins);
        assert_eq!(consensus.max_supply_at_height(u32::MAX - 1), max_coins);
    }
}

#[cfg(all(test, feature = "experimental-script"))]
mod prepared_swiftsync_tests {
    use super::*;

    #[test]
    fn preparation_defers_bad_signatures_but_synchronous_validation_rejects_them() {
        configure_experimental_script_validation(true).unwrap();
        let verifier = experimental_script_verifier().unwrap();
        let blocks: Vec<Block> = include_str!("../../testdata/mainnet_blocks.txt")
            .lines()
            .map(|block| bitcoin::consensus::encode::deserialize_hex(block).unwrap())
            .collect();
        let consensus = Consensus::from(Network::Bitcoin);
        let created = &blocks[9].txdata[0];
        let inputs = HashMap::from([(
            OutPoint::new(created.compute_txid(), 0),
            UtxoData {
                txout: created.output[0].clone(),
                creation_height: 9,
                creation_time: 0,
                is_coinbase: true,
            },
        )]);
        let salt = SipHashKeys::new(1, 2, 3, 4);
        let unspent = HashSet::from([0, 1, 2]);
        let mut block = blocks[170].clone();
        let cutoff = LockTimeCutoff::HeaderTime(block.header.time);
        let synchronous = consensus
            .process_block_swiftsync_full(&block, 170, &unspent, &salt, inputs.clone(), cutoff)
            .unwrap();
        let prepared = consensus
            .prepare_block_swiftsync_full(&block, 170, &unspent, &salt, inputs.clone(), cutoff)
            .unwrap();
        let (delta, pending) = prepared.into_parts();
        let mut expected = SwiftSyncAgg::zero();
        expected.add_utxo(
            &salt,
            &OutPoint::new(created.compute_txid(), 0),
            &created.output[0],
            9,
            true,
        );
        assert!((delta.aggregator_delta + expected).is_zero());
        assert!((synchronous.aggregator_delta + expected).is_zero());
        assert_eq!(delta.unspent_amount, synchronous.unspent_amount);
        assert_eq!(delta.utreexo_adds, synchronous.utreexo_adds);
        assert_eq!(pending.len(), 1);
        for (txid, verification) in pending {
            assert_eq!(txid, block.txdata[1].compute_txid());
            verification.verify(verifier).unwrap();
        }

        // Preserve script execution and monetary validity, but change the signed message.
        block.txdata[1].output[0].value -= Amount::ONE_SAT;
        block.header.merkle_root = block.compute_merkle_root().unwrap();
        let error = consensus
            .process_block_swiftsync_full(&block, 170, &unspent, &salt, inputs.clone(), cutoff)
            .unwrap_err();
        assert!(matches!(
            error,
            BlockchainError::TransactionError(TransactionError {
                error: BlockValidationErrors::ScriptValidationError(_),
                ..
            })
        ));
        let (_, pending) = consensus
            .prepare_block_swiftsync_full(&block, 170, &unspent, &salt, inputs, cutoff)
            .unwrap()
            .into_parts();
        assert_eq!(pending.len(), 1);
        assert!(
            pending
                .into_iter()
                .next()
                .unwrap()
                .1
                .verify(verifier)
                .is_err()
        );
    }
}
