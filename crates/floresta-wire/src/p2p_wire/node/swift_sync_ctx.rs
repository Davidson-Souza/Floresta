// SPDX-License-Identifier: MIT OR Apache-2.0

//! A node that downloads and validates the blockchain, but skips utreexo proofs as they aren't
//! needed to validate the UTXO set with the SwiftSync method.

use std::collections::BTreeMap;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;

use bitcoin::Amount;
use bitcoin::BlockHash;
use bitcoin::Network;
use bitcoin::block::Header as BlockHeader;
use bitcoin::p2p::ServiceFlags;
use floresta_chain::BlockValidationErrors;
use floresta_chain::BlockchainError;
use floresta_chain::ThreadSafeChain;
use floresta_chain::proof_util;
use floresta_chain::pruned_utreexo::IBDState;
use floresta_chain::pruned_utreexo::consensus::Consensus;
use floresta_chain::pruned_utreexo::consensus::SwiftSyncDelta;
use floresta_chain::swift_sync_agg::SipHashKeys;
use floresta_chain::swift_sync_agg::SwiftSyncAgg;
use floresta_common::service_flags;
use hintsfile::Hintsfile;
use rand::Rng;
use rustreexo::node_hash::BitcoinNodeHash;
use rustreexo::stump::Stump;
use tokio::time;
use tokio::time::MissedTickBehavior;
use tracing::debug;
use tracing::error;
use tracing::info;
use tracing::warn;

use crate::node::ConnectionKind;
use crate::node::InflightBlock;
use crate::node::InflightRequests;
use crate::node::NodeNotification;
use crate::node::PeerStatus;
use crate::node::UtreexoNode;
use crate::node::WitnessMode;
use crate::node::WorkerResult;
use crate::node::blocks::BlockAuxData;
use crate::node::blocks::BlockStructureCheckOutcome;
use crate::node::download_window::DownloadWindow;
use crate::node::oneshot::error::TryRecvError;
use crate::node::periodic_job;
use crate::node::try_and_log;
use crate::node_context::LoopControl;
use crate::node_context::NodeContext;
use crate::node_context::PeerId;
use crate::node_handle::UserRequest;
use crate::p2p_wire::error::WireError;
use crate::p2p_wire::peer::PeerMessages;
use crate::p2p_wire::stump_updater::SparseUtreexoAdds;
use crate::p2p_wire::stump_updater::StumpUpdater;
use crate::p2p_wire::stump_updater::StumpUpdaterHandle;

/// Worker count used when the available CPU parallelism cannot be determined.
const DEFAULT_WORKERS: usize = 8;

/// Bounded prefetch backlog, independent of the adaptive network concurrency limit.
const PREFETCH_BLOCKS: usize = 2_000;

/// Distinguishes late worker/callback messages from a subsequent sync attempt.
static NEXT_SESSION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// [`SwiftSync`] is a node that downloads and validates the blockchain but skips utreexo
/// proofs by using SwiftSync.
///
/// This node implements:
///     - `NodeContext`
///     - `UtreexoNode<SwiftSync, Chain>`
#[derive(Default)]
pub struct SwiftSync {
    stump_updater: Option<StumpUpdaterHandle>,

    /// Maximum number of concurrent block-validation tasks for this session.
    max_workers: usize,

    session: u64,

    /// Execution slots are free while the node-owned verifier holds these blocks' plans.
    #[cfg(feature = "experimental-script")]
    awaiting_signatures: BTreeMap<BlockHash, (u32, InflightBlock)>,

    /// Limit on incomplete downloads (body plus required undo), independent of validation.
    download_window: DownloadWindow,

    /// The prefetch budget throttled downloads during the current observation interval.
    download_backpressured: bool,

    /// Interval counters for logging only; never used to select peers or adjust the window.
    diagnostics: DownloadDiagnostics,

    /// Thirty-second slot peaks and queue-pressure timing, used only for logging.
    worker_occupancy: WorkerOccupancy,

    /// The `TxOut` aggregator.
    agg: SwiftSyncAgg,

    /// The secret salt used to compute the aggregator element hashes.
    salt: Arc<SipHashKeys>,

    /// The total unspent amount. Once we reach the SwiftSync stop height, this must be less or
    /// equal than the theoretical supply limit at that height.
    supply: Amount,

    /// The target height for the currently used SwiftSync hints.
    stop_height: u32,

    /// Number of distinct blocks processed successfully in this SwiftSync session.
    processed_blocks: u32,

    /// Height at which SwiftSync was aborted, if any.
    ///
    /// Invalid hints, block data, or unauthenticated undo data abort the session, as does
    /// a final aggregate or maximum-supply failure.
    abort_height: Option<u32>,
}

impl NodeContext for SwiftSync {
    fn block_download_window(&self) -> usize {
        PREFETCH_BLOCKS + self.max_workers
    }

    const TRY_NEW_CONNECTION: u64 = 15; // We want to be well-connected early on
    const NEW_CONNECTIONS_BATCH_SIZE: usize = 12;
    const REQUEST_TIMEOUT: u64 = 2 * 60; // 2 minutes (5 blocks should reach us much faster)
    const MAX_INFLIGHT_REQUESTS: usize = 100; // double the default
    const MAX_OUTGOING_PEERS: usize = 30;
    // Probing download capacity can produce late responses without peer misbehavior.
    const PENALIZE_BLOCK_TIMEOUT: bool = true;
    // Full SwiftSync requests leaf data; AssumeValid needs no auxiliary data.
    const REQUEST_BLOCK_PROOFS: bool = false;
    const ASSUME_STALE: u64 = 2 * 60; // Two minutes without blocks while in IBD is very suspicious

    // A more conservative value than the default of 1 second, since we'll have many peer messages
    const MAINTENANCE_TICK: Duration = Duration::from_secs(5);
}

/// Slot peaks and time with all slots occupied while a downloaded block awaits dispatch.
/// Slots include dispatch/result-queue delay and inline processing, not just CPU execution.
/// Queued blocks have been accepted by the node; messages still in `node_rx` do not count.
struct WorkerOccupancy {
    since: Instant,
    peak: usize,
    last_update: Instant,
    all_busy_with_queue: bool,
    all_busy_with_queue_time: Duration,
}

impl Default for WorkerOccupancy {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            since: now,
            peak: 0,
            last_update: now,
            all_busy_with_queue: false,
            all_busy_with_queue_time: Duration::ZERO,
        }
    }
}

impl WorkerOccupancy {
    /// Accounts for the previous state before recording a queue or slot change.
    fn record(&mut self, now: Instant, occupied: usize, queued: usize, max_workers: usize) {
        if self.all_busy_with_queue {
            self.all_busy_with_queue_time += now.duration_since(self.last_update);
        }
        self.last_update = now;
        self.all_busy_with_queue = occupied == max_workers && queued > 0;
        self.peak = self.peak.max(occupied);
    }

    /// Reports every thirty seconds, or the final partial interval when `finished` is true.
    fn take(
        &mut self,
        now: Instant,
        occupied: usize,
        queued: usize,
        max_workers: usize,
        finished: bool,
    ) -> Option<(Duration, usize, Duration)> {
        let interval = now.duration_since(self.since);
        if interval.is_zero() || (!finished && interval < Duration::from_secs(30)) {
            return None;
        }

        self.record(now, occupied, queued, max_workers);
        let sample = (interval, self.peak, self.all_busy_with_queue_time);
        // Carry the live state across the boundary, but start fresh interval totals.
        self.peak = occupied;
        self.all_busy_with_queue_time = Duration::ZERO;
        self.since = now;
        Some(sample)
    }
}

/// Traffic handled since the previous diagnostic tick, including unneeded block copies.
#[derive(Default)]
struct PeerDownloadDiagnostics {
    received_blocks: u64,
    received_bytes: u64,
    ignored_blocks: u64,
    ignored_bytes: u64,
    /// Needed replies from a different peer than the currently assigned retry recipient.
    other_peer_replies: u64,
}

/// Independent wall-clock counters; unlike probe measurements, these include draining/settling.
struct DownloadDiagnostics {
    since: Instant,
    peers: BTreeMap<PeerId, PeerDownloadDiagnostics>,
    processed_blocks: u64,
    processed_bytes: u64,
    received_undo: u64,
    received_undo_leaves: u64,
    ignored_undo: u64,
    /// Delay from completed message decoding to handling by this node, not network latency.
    max_message_delay: Duration,
    worker_results: u64,
    worker_turnaround: Duration,
    max_worker_turnaround: Duration,
}

impl Default for DownloadDiagnostics {
    fn default() -> Self {
        Self {
            since: Instant::now(),
            peers: BTreeMap::new(),
            processed_blocks: 0,
            processed_bytes: 0,
            received_undo: 0,
            received_undo_leaves: 0,
            ignored_undo: 0,
            max_message_delay: Duration::ZERO,
            worker_results: 0,
            worker_turnaround: Duration::ZERO,
            max_worker_turnaround: Duration::ZERO,
        }
    }
}

impl DownloadDiagnostics {
    /// Counts decoded block payloads when handled, not raw socket traffic.
    /// Node backlogs can shift this rate between intervals; message delay exposes that lag.
    fn received_block(
        &mut self,
        peer: PeerId,
        bytes: usize,
        ignored: bool,
        other_peer: bool,
        message_delay: Duration,
    ) {
        let traffic = self.peers.entry(peer).or_default();
        traffic.received_blocks += 1;
        traffic.received_bytes += bytes as u64;
        if ignored {
            traffic.ignored_blocks += 1;
            traffic.ignored_bytes += bytes as u64;
        } else if other_peer {
            traffic.other_peer_replies += 1;
        }
        self.max_message_delay = self.max_message_delay.max(message_delay);
    }
}

/// Node methods for a [`UtreexoNode`] where its Context is [`SwiftSync`].
/// See [node](crates/floresta-wire/src/p2p_wire/node.rs) for more information.
impl<Chain> UtreexoNode<Chain, SwiftSync>
where
    Chain: ThreadSafeChain,
    WireError: From<Chain::Error>,
{
    /// Parses the SwiftSync hints file and returns an in-memory [`Hintsfile`] representation.
    /// Returns `None` if the file is missing or cannot be read or parsed.
    fn parse_hints_file(datadir: impl AsRef<Path>, network: Network) -> Option<Hintsfile> {
        let path = datadir.as_ref().join(format!("{network}.hints"));

        let mut file = match File::open(&path) {
            Ok(file) => file,
            Err(e) => {
                if e.kind() != std::io::ErrorKind::NotFound {
                    warn!("Could not open SwiftSync hints {}: {e}", path.display());
                }
                return None;
            }
        };

        match Hintsfile::from_reader(&mut file) {
            Ok(hints) => Some(hints),
            Err(e) => {
                warn!("Could not read SwiftSync hints {}: {e}", path.display());
                None
            }
        }
    }

    /// Generates a random salt for this SwiftSync session.
    fn generate_salt() -> Arc<SipHashKeys> {
        let mut rng = rand::rng();

        Arc::new(SipHashKeys::new(
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ))
    }

    /// Returns `true` if SwiftSync failed, due to the hints being invalid or the current chain
    /// being invalid (below the SwiftSync stop height).
    pub fn was_aborted(&self) -> bool {
        self.context.abort_height.is_some()
    }

    /// Incomplete body/undo pairs retain network slots, including while awaiting a retry.
    fn pending_downloads(&self) -> usize {
        self.unprocessed_blocks()
            - self
                .blocks
                .values()
                .filter(|block| {
                    block.block.is_some() && (!self.leaf_data_only || !block.aux_data.is_waiting())
                })
                .count()
    }

    /// Reservations persist through signature completion without occupying execution slots.
    fn pending_work(&self) -> usize {
        let pending = self.unprocessed_blocks();
        #[cfg(feature = "experimental-script")]
        let pending = pending + self.context.awaiting_signatures.len();
        pending
    }

    fn download_headroom(&self) -> usize {
        self.context
            .download_window
            .limit()
            .saturating_sub(self.pending_downloads())
            .min(
                self.context
                    .block_download_window()
                    .saturating_sub(self.pending_work()),
            )
    }

    /// Computes the next blocks to request, and sends a GETDATA request, advancing
    /// `last_block_request` up to the SwiftSync hints `stop_height`.
    fn refill_block_requests(&mut self) {
        // Completing a download pair frees a network slot; workers free prefetch capacity.
        let mut headroom = self.download_headroom();
        while !self.was_aborted() && headroom > 0 {
            if self.leaf_data_only
                && self
                    .ready_peers(self.block_proof_service())
                    .next()
                    .is_none()
            {
                // Do not admit more incomplete pairs, but retain the cursor and retry
                // auxiliary data for existing reservations below.
                break;
            }
            let prev_last_request = self.last_block_request;
            let mut blocks = Vec::with_capacity(SwiftSync::BLOCKS_PER_GETDATA);

            for _ in 0..SwiftSync::BLOCKS_PER_GETDATA.min(headroom) {
                if self.last_block_request >= self.context.stop_height {
                    break;
                }

                let next_height = self.last_block_request + 1;
                let Ok(next_block) = self.chain.get_block_hash(next_height) else {
                    break;
                };

                blocks.push(next_block);
                self.last_block_request = next_height;
            }

            if blocks.is_empty() {
                break;
            }

            if let Err(err) = self.request_blocks(blocks.clone()) {
                // Roll back this batch so missing peers don't make us skip heights.
                self.last_block_request = prev_last_request;
                if !matches!(err, WireError::NoPeersAvailable) {
                    error!("Failed to request blocks: {err:?}");
                }
                break;
            }
            headroom -= blocks.len();
            // Keep a reservation until validation succeeds, even if a failed retry loses
            // its inflight assignment. Auxiliary data and blocks may arrive in either order.
            for hash in blocks {
                if let Some(&(peer, _)) = self.inflight.get(&InflightRequests::Blocks(hash)) {
                    self.blocks.entry(hash).or_insert(InflightBlock {
                        peer,
                        block: None,
                        aux_data: BlockAuxData::Pending,
                        processing_since: None,
                    });
                }
            }
        }
        if self.last_block_request < self.context.stop_height
            && self.pending_work() >= self.context.block_download_window()
            && self.pending_downloads() < self.context.download_window.limit()
        {
            // Only CPU/prefetch backpressure is excluded; missing undo occupies network slots.
            self.context.download_backpressured = true;
        }
        if self.leaf_data_only {
            try_and_log!(self.ask_for_missed_proofs());
        }
    }

    /// Repairs holes in already-requested work, including while the window or tail is draining.
    fn ask_for_missed_blocks(&mut self) -> Result<(), WireError> {
        let missing: Vec<_> = self
            .blocks
            .iter()
            .filter(|(hash, block)| {
                block.block.is_none()
                    && !self
                        .inflight
                        .contains_key(&InflightRequests::Blocks(**hash))
            })
            .map(|(hash, _)| *hash)
            .collect();
        let mut retry_error = None;
        for batch in missing.chunks(SwiftSync::BLOCKS_PER_GETDATA) {
            if let Err(err) = self.request_blocks(batch.to_vec()) {
                retry_error = Some(err);
            }
        }
        retry_error.map_or(Ok(()), Err)
    }

    fn check_connections(&mut self) -> Result<(), WireError> {
        if self.leaf_data_only {
            self.maybe_open_connection(service_flags::UTREEXO_ARCHIVE.into())?;
        }

        if self.connected_peers() >= SwiftSync::MAX_OUTGOING_PEERS {
            self.maybe_disconnect_slowest_peer(&[service_flags::UTREEXO_ARCHIVE.into()], false)?;
        }
        
        let services  = ServiceFlags::NETWORK;
        self.maybe_open_connection(services)
    }

    /// Slots stay occupied until the node handles their results.
    fn busy_workers(&self) -> usize {
        self.blocks
            .values()
            .filter(|b| b.processing_since.is_some())
            .count()
    }

    fn queued_blocks(&self) -> usize {
        self.blocks
            .values()
            .filter(|block| {
                block.processing_since.is_none()
                    && block.block.is_some()
                    && (!self.leaf_data_only || block.aux_data.is_ready())
            })
            .count()
    }

    /// Missing undo partitions into queued intent and successfully sent requests.
    fn undo_requests(&self, now: Instant) -> (usize, usize, Duration) {
        let mut pending = 0;
        let mut inflight = 0;
        let mut oldest = Duration::ZERO;
        if self.leaf_data_only {
            for block in self.blocks.values() {
                if block.processing_since.is_some() {
                    continue;
                }
                match &block.aux_data {
                    BlockAuxData::Pending => pending += 1,
                    BlockAuxData::InFlight { sent_at, .. } => {
                        inflight += 1;
                        oldest = oldest.max(now.saturating_duration_since(*sent_at));
                    }
                    BlockAuxData::Ready(_) | BlockAuxData::Consumed => {}
                }
            }
        }
        (pending, inflight, oldest)
    }

    fn record_worker_occupancy(&mut self) {
        let occupied = self.busy_workers();
        let queued = self.queued_blocks();
        self.context.worker_occupancy.record(
            Instant::now(),
            occupied,
            queued,
            self.context.max_workers,
        );
    }

    /// Starts pending blocks without exceeding the session's worker limit.
    fn pump_swiftsync(&mut self, hints: &mut Hintsfile) -> Result<(), WireError> {
        if self.was_aborted() {
            return Ok(());
        }
        let free = self.context.max_workers.saturating_sub(self.busy_workers());
        if free == 0 {
            return Ok(());
        }

        // Collect hashes first (can't mutate the map while iterating it)
        let to_process: Vec<BlockHash> = self
            .blocks
            .iter()
            .filter(|(_, b)| {
                b.processing_since.is_none()
                    && b.block.is_some()
                    && (!self.leaf_data_only || b.aux_data.is_ready())
            })
            .take(free) // We don't exceed `max_workers`
            .map(|(h, _)| *h)
            .collect();

        for hash in to_process {
            // Prefer storing height in the entry to avoid repeated chain lookups
            let height = self
                .chain
                .get_block_height(&hash)?
                // NOTE: if a previous block was invalid, we will get this error
                .ok_or(BlockchainError::OrphanOrInvalidBlock)?;

            self.start_processing_swiftsync(hash, height, hints)?;
        }

        Ok(())
    }

    /// Spawns a blocking task to process a block with the provided SwiftSync hints.
    fn start_processing_swiftsync(
        &mut self,
        block_hash: BlockHash,
        block_height: u32,
        hints: &mut Hintsfile,
    ) -> Result<(), WireError> {
        debug!("processing block {block_hash}");
        #[cfg(feature = "experimental-script")]
        let signature_slot = if self.leaf_data_only {
            match &self.config.swift_sync_verifier {
                Some(verifier) => match verifier.try_reserve() {
                    Some(slot) => Some(slot),
                    None => return Ok(()),
                },
                None => None,
            }
        } else {
            None
        };
        let leaf_data_only = self.leaf_data_only;
        let entry = self
            .blocks
            .get(&block_hash)
            .ok_or(WireError::BlockNotFound)?;

        if entry.processing_since.is_some() {
            return Ok(()); // already being processed
        }

        // Hints are removed only after processing succeeds
        let block_hints = hints
            .indices_at_height(block_height)
            .expect("unprocessed SwiftSync blocks must retain their hints");

        let unspent_indexes: HashSet<u32> = block_hints.into_iter().collect();

        let block = Arc::clone(entry.block.as_ref().ok_or(WireError::BlockNotFound)?);
        let consensus = Consensus::from(self.network);
        let salt = Arc::clone(&self.context.salt);

        let undo = if leaf_data_only {
            let BlockAuxData::Ready((leaves, _, _)) = &entry.aux_data else {
                return Err(WireError::BlockProofNotFound);
            };
            let prepared = (|| {
                let inputs = proof_util::process_undo(leaves, &block.txdata, block_height, |h| {
                    self.chain.get_mtp_by_height(h).map_err(WireError::from)
                })?;
                let cutoff =
                    consensus.block_lock_time_cutoff(block_height, &block.header, || {
                        self.chain
                            .get_mtp_by_height(block_height - 1)
                            .map_err(WireError::from)
                    })?;
                Ok::<_, WireError>((inputs, cutoff))
            })();
            match prepared {
                Ok(undo) => Some(undo),
                Err(err) => {
                    // Undo is only authenticated by the final aggregate. Fall back to proof
                    // sync without marking this header invalid based on peer-supplied data.
                    self.context.abort_height = Some(block_height);
                    return Err(err);
                }
            }
        } else {
            None
        };

        // Commit the transfer only after preparation succeeds. An error must not leave
        // a consumed record without a worker or a retryable request.
        let entry = self
            .blocks
            .get_mut(&block_hash)
            .expect("prepared block remains reserved");
        if leaf_data_only {
            entry
                .aux_data
                .take_ready()
                .expect("prepared auxiliary data");
        }
        entry.processing_since = Some(Instant::now());
        self.record_worker_occupancy();

        let node_sender = self.node_tx.clone();
        let session = self.context.session;
        tokio::task::spawn_blocking(move || {
            #[cfg(feature = "experimental-script")]
            if let Some(slot) = signature_slot {
                let (inputs, cutoff) = undo.expect("full validation reserves signature capacity");
                match consensus.prepare_block_swiftsync_full(
                    &block,
                    block_height,
                    &unspent_indexes,
                    &salt,
                    inputs,
                    cutoff,
                ) {
                    Ok(prepared) => {
                        // Publish the state transition before any callback can be enqueued,
                        // including an empty plan or an immediately completed backend batch.
                        if node_sender.send(NodeNotification::AwaitingSignatures {
                            block_hash,
                            block_height,
                            session,
                        }).is_ok() {
                            slot.submit(prepared, Box::new(move |result| {
                                let _ = node_sender.send(NodeNotification::FromSignatures {
                                    result,
                                    block_hash,
                                    block_height,
                                    session,
                                });
                            }));
                        }
                    }
                    Err(result) => {
                        // Release admission before waking the node to dispatch more work.
                        drop(slot);
                        let _ = node_sender.send(NodeNotification::FromWorker {
                            result: Err(result),
                            block_hash,
                            block_height,
                            session,
                        });
                    }
                }
                return;
            }
            let result = match undo {
                Some((inputs, cutoff)) => consensus.process_block_swiftsync_full(
                    &block,
                    block_height,
                    &unspent_indexes,
                    &salt,
                    inputs,
                    cutoff,
                ),
                None => {
                    consensus.process_block_swiftsync(&block, block_height, &unspent_indexes, &salt)
                }
            };

            let _ = node_sender.send(NodeNotification::FromWorker {
                result,
                block_hash,
                block_height,
                session,
            });
        });

        Ok(())
    }

    /// Runs SwiftSync up to the hints' stop height, processing downloaded blocks in parallel
    /// while the stump updater applies their additions in height order. Maintains peer
    /// connections and retries timed-out requests until completion, abort or shutdown.
    ///
    /// Uses AssumeValid only when it covers the entire hints range. Otherwise downloads
    /// undo data and witnesses and validates scripts and spent-output consensus rules.
    ///
    /// User block requests are cancelled while SwiftSync runs.
    ///
    /// After processing all blocks, checks that the aggregate of hinted spent outputs
    /// matches the inputs, including their metadata in full-validation mode, and that
    /// supply doesn't exceed the maximum cap at the given height.
    ///
    /// # Errors
    ///
    /// Returns chainstate read or commit errors.
    ///
    /// An invalid chain or failed final check aborts SwiftSync without returning an error.
    /// Use [`Self::was_aborted`] to check whether SwiftSync aborted.
    pub async fn run(mut self, done_cb: impl FnOnce(&Chain)) -> Result<Self, WireError> {
        let Some(mut hints) = Self::parse_hints_file(&self.datadir, self.network) else {
            return Ok(self);
        };

        // We can't safely proceed with an unreadable validation index
        let validation_idx = self.chain.get_validation_index()?;
        if validation_idx >= hints.stop_height() {
            return Ok(self);
        }

        if validation_idx != 0 {
            info!("Skipping SwiftSync: proof sync has already reached height {validation_idx}.");
            return Ok(self);
        }

        self.leaf_data_only = !self
            .chain
            .get_assume_valid_height()?
            .is_some_and(|height| height >= hints.stop_height());

        // Allow as many worker threads as this machine supports. This is helpful for very high
        // bandwidth connections (e.g., > 1 Gbps). Defaults to 4 workers for unknown CPUs.
        self.context.max_workers =
            std::thread::available_parallelism().map_or(DEFAULT_WORKERS, |n| n.get());

        self.witness_mode = if self.leaf_data_only {
            WitnessMode::Full
        } else {
            WitnessMode::Witnessless
        };
        self.context.stop_height = hints.stop_height();

        self.last_block_request = 0;
        self.context.session = NEXT_SESSION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.context.processed_blocks = 0;
        self.context.download_window = DownloadWindow::default();
        self.context.download_backpressured = false;
        // Existing connections may have header-sync traffic; start a fresh socket-read interval.
        self.socket_reads.set_observing(true);
        self.context.diagnostics = DownloadDiagnostics::default();
        self.context.worker_occupancy = WorkerOccupancy::default();
        self.record_worker_occupancy();
        self.chain.update_ibd(IBDState::SwiftSync {
            processed_blocks: 0,
            total_blocks: hints.stop_height(),
        });

        // Initialize the accumulator updater task that will work in parallel to block validation
        self.context.stump_updater =
            Some(StumpUpdater::spawn(Stump::new(), 0, hints.stop_height()));

        // Generate the random salt and kick off SwiftSync!
        self.context.salt = Self::generate_salt();

        info!(
            "Performing SwiftSync up to height {} with up to {} validation workers, download window={} blocks",
            hints.stop_height(),
            self.context.max_workers,
            self.context.download_window.limit(),
        );

        let mut ticker = time::interval(SwiftSync::MAINTENANCE_TICK);
        // If we fall behind, don't "catch up" by running maintenance repeatedly
        ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                biased;

                // Maintenance runs only on tick but has priority
                _ = ticker.tick() => match self.maintenance_tick(&mut hints).await? {
                    LoopControl::Continue => {},
                    LoopControl::Break => break,
                },

                // Handle messages as soon as we find any, otherwise sleep until maintenance
                msg = self.node_rx.recv() => {
                    let Some(msg) = msg else {
                        break;
                    };
                    // We only update the aggregator when reading responses from the workers
                    try_and_log!(self.handle_message(msg, &mut hints).await);

                    if *self.kill_signal.read().await {
                        break;
                    }
                }
            }
        }

        // Release pending accumulator updates when SwiftSync stops or aborts.
        self.context.stump_updater = None;
        #[cfg(feature = "experimental-script")]
        self.context.awaiting_signatures.clear();

        // Ordinary proof sync needs witnesses, including after aborting or stopping SwiftSync.
        self.witness_mode = WitnessMode::Full;
        self.leaf_data_only = false;
        self.socket_reads.set_observing(false);
        done_cb(&self.chain);
        Ok(self)
    }

    /// Performs the periodic maintenance tasks, including checking for the cancel signal, peer
    /// connections, and inflight request timeouts.
    ///
    /// Returns `LoopControl::Break` if we need to break the main `SwiftSync` loop, which may
    /// happen if the kill signal was set, we successfully finished SwiftSync, or we need to abort
    /// operation due to a validation error.
    async fn maintenance_tick(&mut self, hints: &mut Hintsfile) -> Result<LoopControl, WireError> {
        if *self.kill_signal.read().await {
            return Ok(LoopControl::Break);
        }

        if let Some(invalid_h) = self.context.abort_height {
            // The UTXO set has not been authenticated. Restart with proofs, whether the
            // failure came from hints, block data, or peer-supplied undo data.
            error!("Aborting SwiftSync at height {invalid_h}; retrying with authenticated proofs");
            return Ok(LoopControl::Break);
        }

        // If we have reached the SwiftSync stop height, and we have added all the utreexo leaves
        // to the accumulator, we have finished.
        if let Some(final_acc) = self.swift_sync_finished() {
            self.log_download_diagnostics();
            self.log_worker_occupancy(true);
            self.handle_stop_height_reached(final_acc)?;
            return Ok(LoopControl::Break);
        }

        // Snapshot queues before maintenance retries or disconnects change their owners/ages.
        self.log_download_diagnostics();
        self.log_worker_occupancy(false);

        // Checks if we need to open a new connection
        periodic_job!(
            self.last_connection => self.check_connections(),
            SwiftSync::TRY_NEW_CONNECTION,
        );

        // Open new feeler connection periodically
        periodic_job!(
            self.last_feeler => self.open_feeler_connection(),
            SwiftSync::FEELER_INTERVAL,
        );

        // Re-request blocks that haven't arrived in `SwiftSync::REQUEST_TIMEOUT` seconds
        try_and_log!(self.check_for_timeout());
        try_and_log!(self.ask_for_missed_blocks());
        if self.leaf_data_only {
            try_and_log!(self.ask_for_missed_proofs());
        }
        self.update_download_window();

        let assume_stale = Instant::now()
            .duration_since(self.common.last_tip_update)
            .as_secs()
            > SwiftSync::ASSUME_STALE;

        if assume_stale {
            try_and_log!(self.create_connection(ConnectionKind::Extra));
            self.last_tip_update = Instant::now();
        }

        try_and_log!(self.pump_swiftsync(hints));

        self.refill_block_requests();
        Ok(LoopControl::Continue)
    }

    /// Probe download throughput, excluding tail drain and prefetch backpressure.
    fn update_download_window(&mut self) {
        let now = Instant::now();

        // Both provider sets contribute latency; completed-pair throughput below is
        // limited by whichever download is slower, even when their peers differ.
        let response_ms = self
            .median_peer_latency(ServiceFlags::NETWORK)
            .map(|block_ms| {
                if self.leaf_data_only {
                    block_ms.max(
                        self.median_peer_latency(self.block_proof_service())
                            .unwrap_or(block_ms),
                    )
                } else {
                    block_ms
                }
            });
        let backpressured = std::mem::take(&mut self.context.download_backpressured);
        let can_probe = self.last_block_request < self.context.stop_height
            && response_ms.is_some()
            && !backpressured;
        let response_ms = response_ms
            .unwrap_or(1_000.0)
            .clamp(0.0, SwiftSync::REQUEST_TIMEOUT as f64 * 1_000.0);
        let waiting_blocks = self.pending_downloads();
        if let Some(sample) = self.context.download_window.update(
            now,
            Duration::from_secs_f64(response_ms / 1_000.0),
            can_probe,
            waiting_blocks,
        ) {
            info!(
                "SwiftSync download: window_blocks={} waiting_blocks={} connected_peers={} sampled_window_blocks={} download_throughput={:.2} Mbps action={} sample_secs={:.3} sample_bytes={} baseline_window_blocks={:?} baseline_mbps={:?} median_response_ms={:.1}",
                self.context.download_window.limit(),
                waiting_blocks,
                self.connected_peers(),
                sample.measured_limit,
                sample.bytes_per_second * 8.0 / 1_000_000.0,
                sample.action,
                sample.sample_duration.as_secs_f64(),
                sample.sample_bytes,
                sample.baseline_limit,
                sample
                    .baseline_bytes_per_second
                    .map(|rate| rate * 8.0 / 1_000_000.0),
                response_ms,
            );
        }
    }

    /// Logs slot peaks and the percentage of wall time queued blocks had no free worker slot.
    fn log_worker_occupancy(&mut self, finished: bool) {
        let occupied = self.busy_workers();
        let queued = self.queued_blocks();
        if let Some((interval, peak, all_busy_with_queue_time)) =
            self.context.worker_occupancy.take(
                Instant::now(),
                occupied,
                queued,
                self.context.max_workers,
                finished,
            )
        {
            info!(
                "SwiftSync workers: interval_secs={:.3} max_busy_workers={} worker_capacity={} all_busy_with_queue_pct={:.2}",
                interval.as_secs_f64(),
                peak,
                self.context.max_workers,
                100.0 * all_busy_with_queue_time.as_secs_f64() / interval.as_secs_f64(),
            );
        }
    }

    /// Logs independent interval rates and queue snapshots without affecting download decisions.
    /// Socket reads include partial messages and transport/control bytes, not TCP/IP overhead.
    /// Decoded block rates remain separate; neither measures decryption/decoding time.
    fn log_download_diagnostics(&mut self) {
        let now = Instant::now();
        let interval = now.duration_since(self.context.diagnostics.since);
        // The interval timer's immediate first tick has no useful rate to report.
        if interval < Duration::from_millis(1) {
            return;
        }
        let elapsed = interval.as_secs_f64();
        let diagnostics = std::mem::replace(
            &mut self.context.diagnostics,
            DownloadDiagnostics {
                since: now,
                ..Default::default()
            },
        );
        let mbps = |bytes: u64| bytes as f64 * 8.0 / elapsed / 1_000_000.0;
        let socket_reads = self.socket_reads.take();
        let socket_read_bytes: u64 = socket_reads.values().sum();
        // All connections count, including feelers/handshakes and peers that left this interval.
        let socket_read_peers = socket_reads.values().filter(|bytes| **bytes > 0).count();

        // Include idle eligible peers and departed peers with traffic or unreassigned requests.
        let mut queues: BTreeMap<PeerId, (usize, f64)> = BTreeMap::new();
        let mut eligible_peers = 0;
        for (&id, peer) in &self.peers {
            if peer.state == PeerStatus::Ready
                && peer.kind.is_long_lived()
                && peer.services.has(ServiceFlags::NETWORK)
            {
                eligible_peers += 1;
                queues.entry(id).or_default();
            }
        }
        for id in diagnostics.peers.keys() {
            queues.entry(*id).or_default();
        }
        let mut inflight_blocks = 0;
        let mut ages = Vec::new();
        for (request, (peer, sent_at)) in &self.inflight {
            if matches!(request, InflightRequests::Blocks(_)) {
                let age = now.saturating_duration_since(*sent_at).as_secs_f64();
                let (count, oldest) = queues.entry(*peer).or_default();
                *count += 1;
                *oldest = oldest.max(age);
                inflight_blocks += 1;
                ages.push(age);
            }
        }
        ages.sort_by(f64::total_cmp);
        let median_age = ages.get(ages.len() / 2).copied().unwrap_or(0.0);
        let oldest_age = ages.last().copied().unwrap_or(0.0);
        let busy_workers = self.busy_workers();
        let oldest_worker = self
            .blocks
            .values()
            .filter_map(|b| b.processing_since)
            .map(|start| now.saturating_duration_since(start))
            .max()
            .unwrap_or_default();
        let received_blocks: u64 = diagnostics.peers.values().map(|p| p.received_blocks).sum();
        let received_bytes: u64 = diagnostics.peers.values().map(|p| p.received_bytes).sum();
        let ignored_blocks: u64 = diagnostics.peers.values().map(|p| p.ignored_blocks).sum();
        let ignored_bytes: u64 = diagnostics.peers.values().map(|p| p.ignored_bytes).sum();
        let other_peer_replies: u64 = diagnostics
            .peers
            .values()
            .map(|p| p.other_peer_replies)
            .sum();
        let window = self.context.download_window.limit();

        info!(
            "SwiftSync diagnostics: interval_secs={:.3} phase={} window_blocks={} headroom_blocks={} processed_total={} requested_height={} received_block_mbps={:.2} processed_block_mbps={:.2} ignored_block_mbps={:.2} received_blocks={} processed_blocks={} ignored_blocks={} other_peer_replies={} avg_received_block_bytes={} inflight_blocks={} buffered_blocks={} ready_blocks={} busy_workers={} oldest_worker_secs={:.3} avg_worker_turnaround_ms={:.3} max_worker_turnaround_ms={:.3} node_queue_messages={} max_block_message_delay_ms={:.3} eligible_peers={} inflight_peers={} delivering_peers={} max_peer_inflight={} median_request_age_secs={:.1} oldest_request_age_secs={:.1} requests_age_ge_10s={} requests_age_ge_30s={} requests_age_ge_120s={} socket_read_mbps={:.2} socket_read_peers={}",
            elapsed,
            self.context.download_window.phase(now),
            window,
            self.download_headroom(),
            self.context.processed_blocks,
            self.last_block_request,
            mbps(received_bytes),
            mbps(diagnostics.processed_bytes),
            mbps(ignored_bytes),
            received_blocks,
            diagnostics.processed_blocks,
            ignored_blocks,
            other_peer_replies,
            received_bytes.checked_div(received_blocks).unwrap_or(0),
            inflight_blocks,
            self.blocks.len(),
            self.queued_blocks(),
            busy_workers,
            oldest_worker.as_secs_f64(),
            diagnostics.worker_turnaround.as_secs_f64() * 1_000.0
                / diagnostics.worker_results.max(1) as f64,
            diagnostics.max_worker_turnaround.as_secs_f64() * 1_000.0,
            self.node_rx.len(),
            diagnostics.max_message_delay.as_secs_f64() * 1_000.0,
            eligible_peers,
            queues.values().filter(|(count, _)| *count > 0).count(),
            diagnostics
                .peers
                .values()
                .filter(|p| p.received_blocks > 0)
                .count(),
            queues.values().map(|(count, _)| *count).max().unwrap_or(0),
            median_age,
            oldest_age,
            ages.iter().filter(|age| **age >= 10.0).count(),
            ages.iter().filter(|age| **age >= 30.0).count(),
            ages.iter().filter(|age| **age >= 120.0).count(),
            mbps(socket_read_bytes),
            socket_read_peers,
        );

        let (pending_undo, inflight_undo, oldest_undo_request) = self.undo_requests(now);
        let waiting_undo = pending_undo + inflight_undo;
        let oldest_undo_request_secs = oldest_undo_request.as_secs_f64();
        let archive_peers = self
            .ready_peers(service_flags::UTREEXO_ARCHIVE.into())
            .count();
        info!(
            "SwiftSync undo: interval_secs={elapsed:.3} received_undo={} received_undo_leaves={} ignored_undo={} pending_undo={pending_undo} inflight_undo={inflight_undo} waiting_undo={waiting_undo} archive_peers={archive_peers} oldest_undo_request_secs={oldest_undo_request_secs:.1}",
            diagnostics.received_undo, diagnostics.received_undo_leaves, diagnostics.ignored_undo,
        );

        // One compact line per tick avoids per-block logging on the hot path.
        let peers = queues
            .iter()
            .map(|(id, (pending, age))| {
                let traffic = diagnostics.peers.get(id);
                let received = traffic.map_or(0, |p| p.received_bytes);
                let ignored = traffic.map_or(0, |p| p.ignored_bytes);
                let latency = self
                    .peers
                    .get(id)
                    .and_then(|p| p.message_times.value())
                    .map_or_else(|| "-".to_owned(), |ms| format!("{ms:.1}"));
                format!(
                    "{id}/{pending}/{age:.1}/{:.2}/{:.2}/{latency}",
                    mbps(received),
                    mbps(ignored)
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        info!(
            "SwiftSync peers: interval_secs={elapsed:.3} columns=peer/inflight/oldest_secs/received_mbps/ignored_mbps/general_latency_ms peers=[{peers}]"
        );
        // Keep the existing per-peer format intact for previous benchmark analysis scripts.
        let sockets = socket_reads
            .iter()
            .map(|(id, bytes)| format!("{id}/{:.2}", mbps(*bytes)))
            .collect::<Vec<_>>()
            .join(",");
        info!(
            "SwiftSync socket reads: interval_secs={elapsed:.3} columns=peer/socket_read_mbps peers=[{sockets}]"
        );
    }

    /// Returns true if we have requested all blocks up to the stop height, we have received and
    /// processed all of them, and we have added all utreexo leaves to the accumulator.
    fn swift_sync_finished(&mut self) -> Option<Stump> {
        let requesting_blocks = self.last_block_request != self.context.stop_height;

        // We are still requesting or processing blocks
        if requesting_blocks || self.unprocessed_blocks() != 0 {
            return None;
        }

        // Try to get the result from the stump builder task, else keep waiting for it to finish
        let updater = self.context.stump_updater.as_mut().expect("initialized");

        match updater.done.try_recv() {
            Ok(stump) => Some(stump),

            // All blocks have been processed, but the stump builder task hasn't finished yet
            Err(TryRecvError::Empty) => None,

            // These should never happen!
            Err(TryRecvError::Closed) => panic!("Stump builder task was closed without result"),
        }
    }

    /// Called when we process the last SwiftSync block. Verifies that the produced aggregator is
    /// zero and supply is correct. On success marks the chain assumed and exits IBD.
    ///
    /// If one of the two invariants fails, it sets the `abort_height` field.
    fn handle_stop_height_reached(&mut self, final_acc: Stump) -> Result<(), WireError> {
        let stop_height = self.context.stop_height;
        let final_agg = self.context.agg;
        let final_supply = self.context.supply;

        if !final_agg.is_zero() {
            error!("SwiftSync failed with the provided hints file; end aggregator is not zero");

            self.context.abort_height = Some(stop_height);
            return Ok(());
        }

        let consensus = Consensus::from(self.network);
        if final_supply > consensus.max_supply_at_height(stop_height) {
            error!("Aborting SwiftSync: most PoW chain has excess supply ({final_supply})");

            self.context.abort_height = Some(stop_height);
            return Ok(());
        }

        let tip_hash = self.chain.get_block_hash(stop_height)?;

        info!("SwiftSync produced the following accumulator for {tip_hash}: \n{final_acc:?}");
        self.chain.mark_chain_as_assumed(final_acc, tip_hash)?;

        info!("SwiftSync is finished, switching to Utreexo-proof mode");
        Ok(())
    }

    /// Process a message from a peer and handle it accordingly between the variants of [`PeerMessages`].
    async fn handle_message(
        &mut self,
        msg: NodeNotification,
        hints: &mut Hintsfile,
    ) -> Result<(), WireError> {
        match msg {
            NodeNotification::FromUser(request, responder) => {
                self.perform_user_request(request, responder).await;
            }

            NodeNotification::DnsSeedAddresses(addresses) => {
                self.address_man.push_addresses(&addresses);
            }

            NodeNotification::FromPeer(peer, notification, time) => {
                self.register_message_time(&notification, peer, time);

                let Some(unhandled) = self.handle_peer_msg_common(notification, peer)? else {
                    return Ok(());
                };

                match unhandled {
                    PeerMessages::Block(block) => {
                        let hash = block.block_hash();
                        let already_buffered = self
                            .blocks
                            .get(&hash)
                            .is_some_and(|entry| entry.block.is_some());
                        let assigned_peer = self
                            .inflight
                            .get(&InflightRequests::Blocks(hash))
                            .map(|(peer, _)| *peer);
                        self.context.diagnostics.received_block(
                            peer,
                            block.total_size(),
                            already_buffered || assigned_peer.is_none(),
                            assigned_peer.is_some_and(|assigned| assigned != peer),
                            Instant::now().saturating_duration_since(time),
                        );
                        let user_requested = self
                            .inflight_user_requests
                            .contains_key(&UserRequest::Block(hash));
                        // AssumeValid sync requests omit witnesses. Such a response may
                        // advance sync, but must not satisfy a full-block user request.
                        // rust-bitcoin's commitment check accepts entirely stripped
                        // blocks, so inspect the coinbase commitment and witness here.
                        let witnessless_reply = user_requested
                            && self.witness_mode == WitnessMode::Witnessless
                            && block.txdata.first().is_some_and(|coinbase| {
                                coinbase
                                    .input
                                    .first()
                                    .is_some_and(|input| input.witness.is_empty())
                                    && coinbase.output.iter().any(|output| {
                                        let script = output.script_pubkey.as_bytes();
                                        script.len() >= 38
                                            && script
                                                .starts_with(&[0x6a, 0x24, 0xaa, 0x21, 0xa9, 0xed])
                                    })
                            });
                        if user_requested && !witnessless_reply {
                            let syncing = assigned_peer.is_some() && !already_buffered;
                            if self.enforce_block_structure_check_and_retry_user_request(
                                &block, peer,
                            )? == BlockStructureCheckOutcome::UserRequestRetried
                            {
                                if !syncing {
                                    // User-only retries are not new SwiftSync work.
                                    self.inflight.remove(&InflightRequests::Blocks(hash));
                                }
                                return Ok(());
                            }
                            if !syncing {
                                self.check_is_user_block_and_reply(block)?;
                                return Ok(());
                            }
                            // Both consumers need ownership. A dropped user receiver
                            // must not prevent the sync copy from reaching its worker.
                            try_and_log!(self.check_is_user_block_and_reply(block.clone()));
                        }
                        if already_buffered {
                            debug!(
                                "Received block {hash} from peer {peer}, but we already have it"
                            );
                            return Ok(());
                        }

                        let Some(_) = self.inflight.remove(&InflightRequests::Blocks(hash)) else {
                            // Retries cannot cancel old transfers; timeouts already hurt the score.
                            debug!("Ignoring unneeded block {hash} from peer {peer}");
                            return Ok(());
                        };
                        // Count useful block bytes only once the complete download is
                        // available. Neither worker dispatch nor completion is an input.
                        if !self.leaf_data_only
                            || self
                                .blocks
                                .get(&hash)
                                .is_some_and(|entry| entry.aux_data.is_ready())
                        {
                            self.context
                                .download_window
                                .record_bytes(block.total_size(), time);
                        }

                        let entry = self.blocks.entry(hash).or_insert(InflightBlock {
                            peer,
                            block: None,
                            aux_data: BlockAuxData::Pending,
                            processing_since: None,
                        });
                        entry.peer = peer;
                        entry.block = Some(Arc::new(block));
                        self.record_worker_occupancy();

                        self.pump_swiftsync(hints)?;
                        self.refill_block_requests();
                    }

                    PeerMessages::Ready(version) => {
                        self.handle_peer_ready(peer, version)?;
                        try_and_log!(self.check_for_timeout());
                        try_and_log!(self.ask_for_missed_blocks());
                        // New peers can satisfy either half of a pending pair immediately,
                        // rather than waiting for the next maintenance tick.
                        if self.leaf_data_only {
                            try_and_log!(self.ask_for_missed_proofs());
                        }
                        self.refill_block_requests();
                    }

                    PeerMessages::Disconnected(idx) => {
                        try_and_log!(self.handle_disconnection(peer, idx));
                    }

                    PeerMessages::UtreexoProof(proof) => {
                        let hash = proof.block_hash;
                        self.context.diagnostics.received_undo += 1;
                        self.context.diagnostics.received_undo_leaves +=
                            proof.leaf_data.len() as u64;
                        if !self.leaf_data_only
                            || !self.blocks.get(&hash).is_some_and(|block| {
                                block.processing_since.is_none() && block.aux_data.is_waiting()
                            })
                        {
                            self.context.diagnostics.ignored_undo += 1;
                            warn!("Unrequested undo data for {hash} from peer {peer}");
                            self.increase_banscore(peer, 5)?;
                            return Ok(());
                        }
                        self.attach_proof(proof, peer)?;
                        if let Some(block) = self
                            .blocks
                            .get(&hash)
                            .and_then(|entry| entry.block.as_ref())
                        {
                            let bytes = block.total_size();
                            self.context.download_window.record_bytes(bytes, time);
                        }
                        self.pump_swiftsync(hints)?;
                        self.refill_block_requests();
                    }

                    _ => {}
                }
            }

            NodeNotification::FromWorker {
                result,
                block_hash,
                block_height,
                session,
            } => {
                if session != self.context.session {
                    return Ok(());
                }
                self.handle_worker_notification(result, block_hash, block_height, hints)?;
                self.pump_swiftsync(hints)?;
            }
            #[cfg(feature = "experimental-script")]
            NodeNotification::AwaitingSignatures {
                block_hash,
                block_height,
                session,
            } => {
                if session != self.context.session || self.was_aborted() {
                    return Ok(());
                }
                if let Some(block) = self.blocks.remove(&block_hash) {
                    self.record_execution_finished(&block);
                    self.context.awaiting_signatures.insert(block_hash, (block_height, block));
                    self.record_worker_occupancy();
                }
                self.pump_swiftsync(hints)?;
            }
            #[cfg(feature = "experimental-script")]
            NodeNotification::FromSignatures {
                result,
                block_hash,
                block_height,
                session,
            } => {
                if session != self.context.session || self.was_aborted() {
                    return Ok(());
                }
                let Some((height, block)) = self.context.awaiting_signatures.remove(&block_hash) else {
                    return Ok(());
                };
                if height != block_height {
                    self.context.abort_height = Some(height);
                    return Ok(());
                }
                self.finish_worker_block(result, block_hash, height, block, hints)?;
                self.pump_swiftsync(hints)?;
            }
        }

        Ok(())
    }

    fn handle_worker_notification(
        &mut self,
        result: WorkerResult,
        block_hash: BlockHash,
        height: u32,
        hints: &mut Hintsfile,
    ) -> Result<(), WireError> {
        // Ignore remaining worker results after SwiftSync has aborted.
        if self.was_aborted() {
            return Ok(());
        }

        // This block has already been processed: open space for a new worker
        let block = self
            .blocks
            .remove(&block_hash)
            .ok_or(WireError::BlockNotFound)?;
        self.record_worker_occupancy();

        self.record_execution_finished(&block);
        self.finish_worker_block(result, block_hash, height, block, hints)
    }

    fn record_execution_finished(&mut self, block: &InflightBlock) {
        if let Some(start) = block.processing_since {
            let elapsed = start.elapsed();
            let diagnostics = &mut self.context.diagnostics;
            diagnostics.worker_results += 1;
            diagnostics.worker_turnaround += elapsed;
            diagnostics.max_worker_turnaround = diagnostics.max_worker_turnaround.max(elapsed);
        }
    }

    /// Only final successful validation can publish a block's provisional contributions.
    fn finish_worker_block(
        &mut self,
        result: WorkerResult,
        block_hash: BlockHash,
        height: u32,
        block: InflightBlock,
        hints: &mut Hintsfile,
    ) -> Result<(), WireError> {
        match result {
            Ok(SwiftSyncDelta {
                aggregator_delta,
                unspent_amount,
                utreexo_adds,
            }) => {
                // Processing throughput is diagnostic only, never a download-window input.
                let bytes = block.block.as_ref().expect("processed block").total_size();
                self.context.diagnostics.processed_blocks += 1;
                self.context.diagnostics.processed_bytes += bytes as u64;
                self.context.agg += aggregator_delta;
                // Saturating add to avoid panics on overflow (protection against bad hints)
                self.context.supply = self
                    .context
                    .supply
                    .checked_add(unspent_amount)
                    .unwrap_or(Amount::MAX);
                self.pump_utreexo_adds(height, utreexo_adds);

                // Block is valid and not mutated, we can drop these hints from memory
                hints.take_indices(height);
                self.handle_valid_worker_block(block_hash, height, block);

                assert!(self.context.processed_blocks < self.context.stop_height);
                self.context.processed_blocks += 1;

                // Expose the current SwiftSync progress through the FFI API
                self.chain.update_ibd(IBDState::SwiftSync {
                    processed_blocks: self.context.processed_blocks,
                    total_blocks: self.context.stop_height,
                });

                // Refill request capacity freed by processing this block
                self.refill_block_requests();
            }
            Err(e) => {
                let header = block.block.as_ref().expect("processed block").header;
                let peer = block.peer;
                // A recoverable failure must leave the block available for redispatch.
                self.blocks.insert(
                    block_hash,
                    InflightBlock {
                        peer,
                        block: None,
                        aux_data: BlockAuxData::Pending,
                        processing_since: None,
                    },
                );
                let mutated = matches!(
                    &e,
                    BlockchainError::BlockValidation(
                        BlockValidationErrors::BadMerkleRoot
                            | BlockValidationErrors::BadWitnessCommitment
                    )
                );
                if self.leaf_data_only && !mutated {
                    // Even script and amount failures may be caused by forged undo data.
                    // Proof sync will authenticate it before deciding whether the chain is bad.
                    error!("SwiftSync validation failed at {height}: {e}");
                    self.context.abort_height = Some(height);
                } else {
                    self.handle_invalid_block(e, header, height, peer)?;
                }
            }
        };
        Ok(())
    }

    /// Handles sending new utreexo leaves to add. This should only be called when we know the
    /// stump builder task is running (i.e., when there are still blocks to process).
    fn pump_utreexo_adds(&self, height: u32, adds: Vec<BitcoinNodeHash>) {
        let updater = self.context.stump_updater.as_ref().expect("initialized");

        updater
            .tx
            .send((height, SparseUtreexoAdds::new(adds)))
            .expect("addition-only doesn't fail (proofless), updater should be alive");
    }

    fn handle_invalid_block(
        &mut self,
        chain_err: BlockchainError,
        header: BlockHeader,
        height: u32,
        peer: PeerId,
    ) -> Result<(), WireError> {
        error!("Invalid block {header:?} received by peer {peer} reason: {chain_err:?}");
        let block_hash = header.block_hash();

        // Return early if the error is not from block validation (e.g., a database error)
        let Some(e) = Self::block_validation_err(chain_err) else {
            return Ok(());
        };

        match e {
            // Abort SwiftSync if the block is truly invalid
            BlockValidationErrors::InvalidCoinbase(_)
            | BlockValidationErrors::UtxoNotFound(_)
            | BlockValidationErrors::ScriptValidationError(_)
            | BlockValidationErrors::NullPrevOut
            | BlockValidationErrors::EmptyInputs
            | BlockValidationErrors::EmptyOutputs
            | BlockValidationErrors::ScriptError
            | BlockValidationErrors::BlockTooBig
            | BlockValidationErrors::TooManySigops
            | BlockValidationErrors::NotEnoughPow
            | BlockValidationErrors::BadDiffBits
            | BlockValidationErrors::BadVersion
            | BlockValidationErrors::TooManyCoins
            | BlockValidationErrors::NotEnoughMoney
            | BlockValidationErrors::FirstTxIsNotCoinbase
            | BlockValidationErrors::BadCoinbaseOutValue
            | BlockValidationErrors::EmptyBlock
            | BlockValidationErrors::BadBip34
            | BlockValidationErrors::BIP94TimeWarp
            | BlockValidationErrors::UnspendableUTXO
            | BlockValidationErrors::NonFinalTransaction
            | BlockValidationErrors::CoinbaseNotMatured
            | BlockValidationErrors::BadRelativeLockTime
            | BlockValidationErrors::DuplicateInput => {
                self.context.abort_height = Some(height);
                try_and_log!(self.chain.invalidate_block(block_hash));
            }

            // This block's txdata doesn't match the txid or wtxid merkle root. This can be a
            // mutated block, so we can't invalidate it since the original txdata may be valid.
            BlockValidationErrors::BadMerkleRoot | BlockValidationErrors::BadWitnessCommitment => {
                // Re-insert the block request so that we can retry it after banning this peer
                self.inflight
                    .insert(InflightRequests::Blocks(block_hash), (peer, Instant::now()));
            }

            // No proofs involved in SwiftSync (we use implicit deletion instead)
            BlockValidationErrors::InvalidUtreexoProof => {}

            BlockValidationErrors::BlockExtendsAnOrphanChain
            | BlockValidationErrors::BlockDoesntExtendTip => {
                // The SwiftSync blocks are from our best chain, so this should never happen.
                error!("BUG: block {block_hash} from peer {peer} returned: {e:?}");
                return Ok(());
            }
        }

        warn!("Block {block_hash} from peer {peer} is invalid, banning peer");
        self.disconnect_and_ban(peer)?;

        Err(WireError::PeerMisbehaving)
    }

    /// This method is currently just about updating metrics, but may be changed to persist the
    /// SwiftSync progress.
    fn handle_valid_worker_block(
        &mut self,
        block_hash: BlockHash,
        height: u32,
        block: InflightBlock,
    ) {
        if height % 1000 == 0 {
            info!(
                "SwiftSync block: block_hash={block_hash} height={height} tx_count={}",
                block.block.as_ref().expect("processed block").txdata.len(),
            );
        }

        // TODO(@davidson) implement a way to index/notify this block
        self.last_tip_update = Instant::now();

        // Update metrics
        let elapsed = block
            .processing_since
            .expect("Block was processed, this field is `Some`")
            .elapsed()
            .as_secs_f64();

        self.block_sync_avg.add(elapsed);

        #[cfg(feature = "metrics")]
        {
            use floresta_metrics::get_metrics;

            let avg = self.block_sync_avg.value().expect("at least one sample");
            let metrics = get_metrics();
            metrics.block_height.set(height.into());
            metrics.avg_block_processing_time.set(avg);
        }
    }
}

#[cfg(test)]
mod tests {
    use bitcoin::Block;
    use bitcoin::consensus::deserialize;
    use bitcoin::consensus::encode::deserialize_hex;
    use bitcoin::consensus::serialize;
    use bitcoin::hashes::Hash;
    use floresta_chain::ChainState;
    use floresta_chain::FlatChainStore;
    use floresta_chain::pruned_utreexo::BlockchainInterface;
    use floresta_chain::pruned_utreexo::UpdatableChainstate;
    use floresta_common::Ema;
    use hintsfile::EliasFano;
    use hintsfile::HintsfileBuilder;
    use tokio::sync::mpsc::UnboundedReceiver;
    use tokio::sync::mpsc::unbounded_channel;
    use tokio::time::timeout;

    use super::*;
    use crate::block_proof::UtreexoProof;
    use crate::node::LocalPeerView;
    use crate::node::NodeRequest;
    use crate::node::PeerStatus;
    use crate::node::running_ctx::RunningNode;
    use crate::node_handle::NodeResponse;
    use crate::p2p_wire::tests::utils::BlockDefect;
    use crate::p2p_wire::tests::utils::SetupNodeArgs;
    use crate::p2p_wire::tests::utils::setup_node;
    use crate::p2p_wire::tests::utils::synthetic_block;
    use crate::p2p_wire::transport::TransportProtocol;

    fn user_request_hints() -> Hintsfile {
        Hintsfile::from_reader(
            &mut File::open("./src/p2p_wire/tests/test_data/bitcoin.hints").unwrap(),
        )
        .unwrap()
    }

    fn witness_block() -> Block {
        let mut block = synthetic_block(BlockDefect::None);
        block.txdata[0].input[0].witness.push([0u8; 32]);
        let commitment =
            Block::compute_witness_commitment(&block.witness_root().unwrap(), &[0u8; 32]);
        let mut script = vec![0x6a, 0x24, 0xaa, 0x21, 0xa9, 0xed];
        script.extend_from_slice(commitment.as_ref());
        block.txdata[0].output.push(bitcoin::TxOut {
            value: Amount::ZERO,
            script_pubkey: bitcoin::ScriptBuf::from_bytes(script),
        });
        block.header.merkle_root = block.compute_merkle_root().unwrap();
        block
    }

    #[tokio::test]
    async fn user_requests_are_not_starved_by_sync_downloads() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.context.stop_height = 0;
        node.peer_ids = vec![0, 1];
        for id in 0..RunningNode::MAX_INFLIGHT_REQUESTS as u32 {
            node.inflight
                .insert(InflightRequests::Connect(id), (0, Instant::now()));
        }
        let mut hints = user_request_hints();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::GetConnectionCount, sender),
            &mut hints,
        )
        .await
        .unwrap();
        assert!(matches!(
            receiver.await.unwrap(),
            NodeResponse::GetConnectionCount(2)
        ));

        let block = witness_block();
        let hash = block.block_hash();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::Block(hash), sender),
            &mut hints,
        )
        .await
        .unwrap();
        let peer = node.inflight_user_requests[&UserRequest::Block(hash)].0;
        node.handle_message(
            NodeNotification::FromPeer(peer, PeerMessages::Block(block.clone()), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        let NodeResponse::Block(Some(reply)) = receiver.await.unwrap() else {
            panic!("missing user block")
        };
        assert_eq!(reply, block);
        assert!(node.blocks.is_empty());
        assert!(!node.inflight.contains_key(&InflightRequests::Blocks(hash)));

        // Even a full user-fetch queue must not prevent local status replies.
        let mut receivers = Vec::new();
        for _ in 0..RunningNode::MAX_INFLIGHT_REQUESTS {
            let (sender, receiver) = tokio::sync::oneshot::channel();
            receivers.push(receiver);
            node.inflight_user_requests.insert(
                UserRequest::Block(BlockHash::hash(&receivers.len().to_le_bytes())),
                (peer, Instant::now(), sender),
            );
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::GetPeerInfo, sender),
            &mut hints,
        )
        .await
        .unwrap();
        let NodeResponse::GetPeerInfo(peers) = receiver.await.unwrap() else {
            panic!("missing peer info")
        };
        assert_eq!(peers.len(), 2);
    }

    #[tokio::test]
    async fn canceled_user_block_request_does_not_drop_sync_data() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.context.stop_height = 0;
        node.context.max_workers = 0;
        node.leaf_data_only = true;
        node.witness_mode = WitnessMode::Full;
        let mut hints = user_request_hints();
        let block = witness_block();
        let hash = block.block_hash();
        node.inflight
            .insert(InflightRequests::Blocks(hash), (0, Instant::now()));
        let (sender, receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::Block(hash), sender),
            &mut hints,
        )
        .await
        .unwrap();
        drop(receiver);
        node.handle_message(
            NodeNotification::FromPeer(0, PeerMessages::Block(block.clone()), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        assert_eq!(node.blocks[&hash].block.as_deref(), Some(&block));
        assert!(!node.inflight.contains_key(&InflightRequests::Blocks(hash)));
        assert!(
            !node
                .inflight_user_requests
                .contains_key(&UserRequest::Block(hash))
        );
    }

    #[tokio::test]
    async fn user_block_reply_does_not_consume_full_sync_block() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.context.stop_height = 0;
        node.context.max_workers = 0;
        node.leaf_data_only = true;
        node.witness_mode = WitnessMode::Full;
        let mut hints = user_request_hints();
        let block = witness_block();
        let hash = block.block_hash();
        node.inflight
            .insert(InflightRequests::Blocks(hash), (0, Instant::now()));
        let (sender, receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::Block(hash), sender),
            &mut hints,
        )
        .await
        .unwrap();
        node.handle_message(
            NodeNotification::FromPeer(0, PeerMessages::Block(block.clone()), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        let NodeResponse::Block(Some(reply)) = receiver.await.unwrap() else {
            panic!("missing user block")
        };
        assert_eq!(reply, block);
        assert_eq!(node.blocks[&hash].block.as_deref(), Some(&block));
        assert!(!node.inflight.contains_key(&InflightRequests::Blocks(hash)));
    }

    #[tokio::test]
    async fn user_block_waits_for_witnesses_during_assume_valid_sync() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.context.stop_height = 0;
        node.context.max_workers = 0;
        node.witness_mode = WitnessMode::Witnessless;
        let mut hints = user_request_hints();
        let block = witness_block();
        let hash = block.block_hash();
        let mut stripped = block.clone();
        stripped.txdata[0].input[0].witness.clear();
        node.inflight
            .insert(InflightRequests::Blocks(hash), (0, Instant::now()));
        let (sender, mut receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::Block(hash), sender),
            &mut hints,
        )
        .await
        .unwrap();
        node.handle_message(
            NodeNotification::FromPeer(0, PeerMessages::Block(stripped.clone()), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        assert_eq!(
            receiver.try_recv().unwrap_err(),
            tokio::sync::oneshot::error::TryRecvError::Empty
        );
        assert_eq!(node.blocks[&hash].block.as_deref(), Some(&stripped));
        node.handle_message(
            NodeNotification::FromPeer(0, PeerMessages::Block(block.clone()), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        let NodeResponse::Block(Some(reply)) = receiver.await.unwrap() else {
            panic!("missing full block")
        };
        assert_eq!(reply, block);
        assert_eq!(node.blocks[&hash].block.as_deref(), Some(&stripped));
        assert_eq!(node.peers[&0].banscore, 0);
    }

    #[tokio::test]
    async fn user_only_bad_block_retry_does_not_create_sync_work() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.context.stop_height = 0;
        node.witness_mode = WitnessMode::Full;
        let mut hints = user_request_hints();
        let block = witness_block();
        let hash = block.block_hash();
        let (sender, receiver) = tokio::sync::oneshot::channel();
        node.handle_message(
            NodeNotification::FromUser(UserRequest::Block(hash), sender),
            &mut hints,
        )
        .await
        .unwrap();
        let peer = node.inflight_user_requests[&UserRequest::Block(hash)].0;
        let mut mutated = block.clone();
        mutated.txdata[0].output[0].value = Amount::ZERO;
        node.handle_message(
            NodeNotification::FromPeer(peer, PeerMessages::Block(mutated), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        assert!(!node.inflight.contains_key(&InflightRequests::Blocks(hash)));
        let replacement = node.inflight_user_requests[&UserRequest::Block(hash)].0;
        assert_ne!(replacement, peer);
        node.handle_message(
            NodeNotification::FromPeer(
                replacement,
                PeerMessages::Block(block.clone()),
                Instant::now(),
            ),
            &mut hints,
        )
        .await
        .unwrap();
        let NodeResponse::Block(Some(reply)) = receiver.await.unwrap() else {
            panic!("missing retried block")
        };
        assert_eq!(reply, block);
        assert!(node.blocks.is_empty());
    }

    #[tokio::test]
    async fn full_sync_pairs_either_arrival_order_without_height_ordering() {
        let dir = tempfile::tempdir().unwrap();
        let args = SetupNodeArgs::new(
            Vec::new(),
            false,
            Network::Bitcoin,
            dir.path().to_str().unwrap().to_owned(),
            2,
        );
        let mut node = setup_node::<SwiftSync>(args);
        let (tx, mut requests) = unbounded_channel();
        let services = ServiceFlags::NETWORK | service_flags::UTREEXO_ARCHIVE.into();
        let mut message_times = Ema::with_half_life_50();
        message_times.add(1.0);
        node.peers.insert(
            0,
            LocalPeerView {
                message_times,
                address: "127.0.0.1:8333".parse().unwrap(),
                services,
                user_agent: "pair-order-test".into(),
                height: 2,
                time_offset: 0,
                state: PeerStatus::Ready,
                channel: tx,
                kind: ConnectionKind::OutboundFullRelay(services),
                banscore: 0,
                _last_message: Instant::now(),
                transport_protocol: TransportProtocol::V2,
            },
        );
        for service in [ServiceFlags::NETWORK, service_flags::UTREEXO_ARCHIVE.into()] {
            node.peer_by_service.insert(service, vec![0]);
        }
        node.leaf_data_only = true;
        node.last_block_request = 0;
        node.context.stop_height = 2;
        node.context.max_workers = 1;
        node.context.salt = Arc::new(SipHashKeys::new(1, 2, 3, 4));
        node.context.stump_updater = Some(StumpUpdater::spawn(Stump::new(), 0, 2));

        let path = dir.path().join("bitcoin.hints");
        let mut builder = HintsfileBuilder::new(File::create(&path).unwrap())
            .initialize(2)
            .unwrap();
        for _ in 0..2 {
            builder.append(EliasFano::compress(&[0])).unwrap();
        }
        builder.finish().unwrap();
        let mut hints = Hintsfile::from_reader(&mut File::open(path).unwrap()).unwrap();
        let blocks: Vec<Block> =
            include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                .lines()
                .skip(1)
                .take(2)
                .map(|hex| deserialize_hex(hex).unwrap())
                .collect();

        node.refill_block_requests();
        let mut requested_blocks = Vec::new();
        let mut requested_undo = HashSet::new();
        while let Ok(request) = requests.try_recv() {
            match request {
                NodeRequest::GetBlock(hashes, WitnessMode::Full) => requested_blocks = hashes,
                NodeRequest::GetBlockProof((hash, _, _, mask)) => {
                    assert_eq!(deserialize::<u8>(&serialize(&mask)).unwrap(), 4);
                    requested_undo.insert(hash);
                }
                other => panic!("unexpected request: {other:?}"),
            }
        }
        assert_eq!(
            requested_blocks,
            blocks.iter().map(Block::block_hash).collect::<Vec<_>>()
        );
        assert_eq!(requested_undo, requested_blocks.iter().copied().collect());
        assert_eq!(node.unprocessed_blocks(), 2);

        // Process height 2 first, with undo arriving before its block. Height 1 arrives
        // block-first. Neither half may start validation on its own.
        for (index, undo_first) in [(1, true), (0, false)] {
            let block = blocks[index].clone();
            let hash = block.block_hash();
            let undo = PeerMessages::UtreexoProof(UtreexoProof {
                block_hash: hash,
                leaf_data: Vec::new(),
                targets: Vec::new(),
                proof_hashes: Vec::new(),
            });
            let block = PeerMessages::Block(block);
            let (first, second) = if undo_first {
                (undo, block)
            } else {
                (block, undo)
            };
            node.handle_message(
                NodeNotification::FromPeer(0, first, Instant::now()),
                &mut hints,
            )
            .await
            .unwrap();
            assert!(node.blocks[&hash].processing_since.is_none());
            assert_eq!(node.context.processed_blocks, (1 - index) as u32);

            node.handle_message(
                NodeNotification::FromPeer(0, second, Instant::now()),
                &mut hints,
            )
            .await
            .unwrap();
            assert!(node.blocks[&hash].processing_since.is_some());
            let result = timeout(Duration::from_secs(10), node.node_rx.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(result, NodeNotification::FromWorker { .. }));
            node.handle_message(result, &mut hints).await.unwrap();
            assert_eq!(node.context.processed_blocks, (2 - index) as u32);
            assert!(!node.blocks.contains_key(&hash));
        }
        let stump = timeout(
            Duration::from_secs(10),
            &mut node.context.stump_updater.as_mut().unwrap().done,
        )
        .await
        .unwrap()
        .unwrap();
        node.handle_stop_height_reached(stump).unwrap();
        assert!(!node.was_aborted());
        assert_eq!(node.chain.get_validation_index().unwrap(), 2);
        assert_eq!(node.chain.get_acc().leaves, 2);
    }

    #[tokio::test]
    async fn mutated_full_sync_blocks_retry_without_aborting() {
        for error in [
            BlockValidationErrors::BadMerkleRoot,
            BlockValidationErrors::BadWitnessCommitment,
        ] {
            let (mut node, mut receivers, _dir) = node_with_blocks(1);
            node.leaf_data_only = true;
            let block: Block = deserialize_hex(
                include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                    .lines()
                    .nth(1)
                    .unwrap(),
            )
            .unwrap();
            let hash = block.block_hash();
            node.blocks.insert(hash, InflightBlock {
                peer: 0,
                block: Some(Arc::new(block)),
                aux_data: BlockAuxData::Consumed,
                processing_since: Some(Instant::now()),
            });
            let mut hints = Hintsfile::from_reader(
                &mut File::open("./src/p2p_wire/tests/test_data/bitcoin.hints").unwrap(),
            ).unwrap();
            let _ = node.handle_worker_notification(
                Err(BlockchainError::BlockValidation(error)), hash, 1, &mut hints,
            );
            assert!(!node.was_aborted());
            assert_eq!(node.chain.get_best_block().unwrap(), (1, hash));
            assert_eq!(node.context.processed_blocks, 0);
            assert!(hints.indices_at_height(1).is_some());
            assert!(node.blocks[&hash].block.is_none());
            assert!(node.blocks[&hash].processing_since.is_none());
            let address_id = node.peers[&0].address.id;
            node.handle_disconnection(0, address_id).unwrap();
            assert_eq!(node.inflight[&InflightRequests::Blocks(hash)].0, 1);
            assert!(matches!(
                receivers[1].try_recv().unwrap(),
                NodeRequest::GetBlock(hashes, _) if hashes == vec![hash]
            ));
        }
    }

    #[tokio::test]
    async fn forged_undo_aborts_without_invalidating_headers() {
        let dir = tempfile::tempdir().unwrap();
        let args = SetupNodeArgs::new(
            Vec::new(),
            false,
            Network::Bitcoin,
            dir.path().to_str().unwrap().to_owned(),
            1,
        );
        let mut node = setup_node::<SwiftSync>(args);
        node.leaf_data_only = true;
        let block: Block = deserialize_hex(
            include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                .lines()
                .nth(1)
                .unwrap(),
        )
        .unwrap();
        let hash = block.block_hash();
        // A coinbase-only block cannot consume any supplied undo leaf.
        node.blocks.insert(
            hash,
            InflightBlock {
                peer: 0,
                block: Some(Arc::new(block)),
                aux_data: BlockAuxData::Ready((
                    vec![floresta_chain::CompactLeafData {
                        header_code: 1,
                        amount: 0,
                        spk_ty: floresta_chain::ScriptPubKeyKind::Other(Box::default()),
                    }],
                    rustreexo::proof::Proof::default(),
                    1,
                )),
                processing_since: None,
            },
        );
        let mut hints = Hintsfile::from_reader(
            &mut File::open("./src/p2p_wire/tests/test_data/bitcoin.hints").unwrap(),
        )
        .unwrap();
        assert!(
            node.start_processing_swiftsync(hash, 1, &mut hints)
                .is_err()
        );
        assert!(node.was_aborted());
        assert!(node.blocks[&hash].processing_since.is_none());
        assert!(node.blocks[&hash].aux_data.is_ready());
        assert_eq!(node.chain.get_best_block().unwrap(), (1, hash));
        assert_eq!(node.chain.get_validation_index().unwrap(), 0);
        assert_eq!(node.chain.get_acc().leaves, 0);
    }

    #[cfg(feature = "experimental-script")]
    mod asynchronous_signatures {
        use std::sync::atomic::AtomicUsize;
        use std::sync::atomic::Ordering;

        use floresta_chain::pruned_utreexo::consensus::PreparedSwiftSyncBlock;
        use floresta_chain::pruned_utreexo::consensus::SwiftSyncVerificationSlot;
        use floresta_chain::pruned_utreexo::consensus::SwiftSyncVerifier;
        use parking_lot::Mutex;

        use super::*;

        type Completion = Box<dyn FnOnce(WorkerResult) + Send>;

        #[derive(Default)]
        struct DelayedState {
            reserved: AtomicUsize,
            pending: Mutex<Vec<(PreparedSwiftSyncBlock, Completion)>>,
        }

        #[derive(Default)]
        struct DelayedVerifier(Arc<DelayedState>);

        impl std::fmt::Debug for DelayedVerifier {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("DelayedVerifier")
            }
        }

        struct Slot(Arc<DelayedState>);

        impl Drop for Slot {
            fn drop(&mut self) {
                self.0.reserved.fetch_sub(1, Ordering::AcqRel);
            }
        }

        impl SwiftSyncVerifier for DelayedVerifier {
            fn try_reserve(&self) -> Option<Box<dyn SwiftSyncVerificationSlot>> {
                let counter = &self.0.reserved;
                let mut count = counter.load(Ordering::Acquire);
                loop {
                    if count >= 2 {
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
                Some(Box::new(Slot(self.0.clone())))
            }
        }

        impl SwiftSyncVerificationSlot for Slot {
            fn submit(self: Box<Self>, block: PreparedSwiftSyncBlock, completion: Completion) {
                let state = self.0.clone();
                state.pending.lock().push((
                    block,
                    Box::new(move |result| {
                        drop(self);
                        completion(result);
                    }),
                ));
            }
        }

        async fn wait_pending(verifier: &DelayedVerifier, count: usize) {
            timeout(Duration::from_secs(10), async {
                while verifier.0.pending.lock().len() != count {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }

        async fn next_message(node: &mut TestNode) -> NodeNotification {
            timeout(Duration::from_secs(10), node.node_rx.recv())
                .await
                .unwrap()
                .unwrap()
        }

        /// A held signature backend must not pin the only execution worker. Admission stays
        /// bounded, out-of-order success commits only its own hints, and invalid signatures
        /// reach the node without authenticating undo or invalidating chain headers.
        #[tokio::test]
        async fn delayed_signatures_release_workers_and_report_failure_to_node() {
            let (mut node, _requests, dir) = node_with_blocks(3);
            let verifier = Arc::new(DelayedVerifier::default());
            node.config.swift_sync_verifier = Some(verifier.clone());
            node.leaf_data_only = true;
            node.context.max_workers = 1;
            node.context.stop_height = 3;
            node.last_block_request = 3;
            node.context.session = 42;
            node.context.salt = Arc::new(SipHashKeys::new(1, 2, 3, 4));
            node.context.stump_updater = Some(StumpUpdater::spawn(Stump::new(), 0, 3));
            let path = dir.path().join("async.hints");
            let mut builder = HintsfileBuilder::new(File::create(&path).unwrap())
                .initialize(3)
                .unwrap();
            for _ in 0..3 {
                builder.append(EliasFano::compress(&[0])).unwrap();
            }
            builder.finish().unwrap();
            let mut hints = Hintsfile::from_reader(&mut File::open(path).unwrap()).unwrap();
            for hex in include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                .lines()
                .skip(1)
                .take(3)
            {
                let block: Block = deserialize_hex(hex).unwrap();
                node.blocks.insert(
                    block.block_hash(),
                    InflightBlock {
                        peer: 0,
                        block: Some(Arc::new(block)),
                        aux_data: BlockAuxData::Ready((
                            Vec::new(),
                            rustreexo::proof::Proof::default(),
                            0,
                        )),
                        processing_since: None,
                    },
                );
            }
            node.pump_swiftsync(&mut hints).unwrap();
            let mut executed = Vec::new();
            for _ in 0..2 {
                let message = next_message(&mut node).await;
                let NodeNotification::AwaitingSignatures {
                    block_hash,
                    block_height,
                    ..
                } = &message
                else {
                    panic!("execution must return before signature completion: {message:?}");
                };
                executed.push((*block_hash, *block_height));
                // Fix submission order without releasing any verification callback.
                wait_pending(&verifier, executed.len()).await;
                node.handle_message(message, &mut hints).await.unwrap();
            }
            wait_pending(&verifier, 2).await;
            assert_eq!(node.busy_workers(), 0);
            assert_eq!(node.queued_blocks(), 1);
            assert_eq!(node.context.awaiting_signatures.len(), 2);
            assert_eq!(node.pending_work(), 3);
            assert_eq!(node.context.processed_blocks, 0);
            assert_eq!(node.context.supply, Amount::ZERO);
            assert_eq!(node.chain.get_validation_index().unwrap(), 0);
            for height in 1..=3 {
                assert!(hints.indices_at_height(height).is_some());
            }

            // Complete the second block first. Its callback frees admission and wakes the
            // node, which immediately gives the idle worker the third block.
            let (prepared, complete) = verifier.0.pending.lock().remove(1);
            let (delta, plans) = prepared.into_parts();
            assert!(plans.is_empty()); // These early historical blocks are coinbase-only.
            complete(Ok(delta));
            let message = next_message(&mut node).await;
            node.handle_message(message, &mut hints).await.unwrap();
            assert_eq!(node.context.processed_blocks, 1);
            assert!(hints.indices_at_height(executed[0].1).is_some());
            assert!(hints.indices_at_height(executed[1].1).is_none());
            assert_eq!(node.busy_workers(), 1);
            let execution = next_message(&mut node).await;
            assert!(matches!(
                execution,
                NodeNotification::AwaitingSignatures { .. }
            ));
            // Queue a completion before handling its execution notification: sender ordering
            // must still establish awaiting-signatures before the node handles the result.
            wait_pending(&verifier, 2).await;
            let (prepared, complete) = verifier.0.pending.lock().remove(1);
            let (delta, _) = prepared.into_parts();
            complete(Ok(delta));
            node.handle_message(execution, &mut hints).await.unwrap();
            let message = next_message(&mut node).await;
            node.handle_message(message, &mut hints).await.unwrap();
            assert_eq!(node.context.processed_blocks, 2);

            let (_, complete) = verifier.0.pending.lock().remove(0);
            complete(Err(BlockchainError::BlockValidation(
                BlockValidationErrors::ScriptError,
            )));
            let message = next_message(&mut node).await;
            node.handle_message(message, &mut hints).await.unwrap();
            assert!(node.was_aborted());
            assert_eq!(node.context.processed_blocks, 2);
            assert!(hints.indices_at_height(executed[0].1).is_some());
            assert_eq!(node.chain.get_best_block().unwrap().0, 3);
            assert_eq!(node.chain.get_validation_index().unwrap(), 0);
            assert_eq!(node.chain.get_acc().leaves, 0);
            assert_eq!(verifier.0.reserved.load(Ordering::Acquire), 0);

            // Late failure from an older session must not abort a fresh attempt.
            node.context.abort_height = None;
            node.context.session = 43;
            node.handle_message(
                NodeNotification::FromSignatures {
                    result: Err(BlockchainError::BlockValidation(
                        BlockValidationErrors::ScriptError,
                    )),
                    block_hash: executed[0].0,
                    block_height: executed[0].1,
                    session: 42,
                },
                &mut hints,
            )
            .await
            .unwrap();
            assert!(!node.was_aborted());
        }
    }

    type TestNode = UtreexoNode<Arc<ChainState<FlatChainStore>>, SwiftSync>;

    fn node_with_blocks(
        num_blocks: usize,
    ) -> (
        TestNode,
        Vec<UnboundedReceiver<NodeRequest>>,
        tempfile::TempDir,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let args = SetupNodeArgs::new(
            Vec::new(),
            false,
            Network::Bitcoin,
            dir.path().to_str().unwrap().to_owned(),
            num_blocks,
        );
        let mut node = setup_node::<SwiftSync>(args);
        let services = ServiceFlags::NETWORK | service_flags::UTREEXO_ARCHIVE.into();
        let mut receivers = Vec::new();
        for id in 0..2 {
            let (channel, receiver) = unbounded_channel();
            receivers.push(receiver);
            let mut message_times = Ema::with_half_life_50();
            message_times.add(1.0);
            node.peers.insert(
                id,
                LocalPeerView {
                    message_times,
                    address: "127.0.0.1:8333".parse().unwrap(),
                    services,
                    user_agent: "download-test".into(),
                    height: num_blocks as u32,
                    time_offset: 0,
                    state: PeerStatus::Ready,
                    channel,
                    kind: ConnectionKind::Manual,
                    banscore: 0,
                    _last_message: Instant::now(),
                    transport_protocol: TransportProtocol::V2,
                },
            );
        }
        for service in [ServiceFlags::NETWORK, service_flags::UTREEXO_ARCHIVE.into()] {
            node.peer_by_service.insert(service, vec![0, 1]);
        }
        node.context.stop_height = num_blocks as u32;
        node.context.max_workers = DEFAULT_WORKERS;
        (node, receivers, dir)
    }

    #[tokio::test]
    async fn full_sync_admission_waits_for_a_ready_archive_without_skipping_heights() {
        for leaf_data_only in [true, false] {
            let (mut node, mut requests, _dir) = node_with_blocks(3);
            node.leaf_data_only = leaf_data_only;
            node.peers.get_mut(&0).unwrap().services = ServiceFlags::NETWORK;
            node.peers.get_mut(&1).unwrap().state = PeerStatus::Awaiting;

            node.refill_block_requests();
            if leaf_data_only {
                assert_eq!(node.last_block_request, 0);
                assert!(node.blocks.is_empty());
                assert!(requests.iter_mut().all(|rx| rx.try_recv().is_err()));

                // Previously admitted work still retries its missing body without an archive.
                let hash = node.chain.get_block_hash(1).unwrap();
                node.last_block_request = 1;
                node.blocks.insert(
                    hash,
                    InflightBlock {
                        peer: 0,
                        block: None,
                        aux_data: BlockAuxData::Pending,
                        processing_since: None,
                    },
                );
                node.ask_for_missed_blocks().unwrap();
                assert!(matches!(
                    requests[0].try_recv().unwrap(),
                    NodeRequest::GetBlock(hashes, _) if hashes == vec![hash]
                ));
                node.refill_block_requests();
                assert_eq!(node.last_block_request, 1);
                assert_eq!(node.undo_requests(Instant::now()), (1, 0, Duration::ZERO));
                assert!(requests.iter_mut().all(|rx| rx.try_recv().is_err()));
            } else {
                assert_eq!(node.last_block_request, 3);
                assert_eq!(node.undo_requests(Instant::now()), (0, 0, Duration::ZERO));
            }

            node.peers.get_mut(&1).unwrap().state = PeerStatus::Ready;
            node.refill_block_requests();
            assert_eq!(node.last_block_request, 3);
            for height in 1..=3 {
                let hash = node.chain.get_block_hash(height).unwrap();
                assert!(node.blocks.contains_key(&hash));
                assert!(node.inflight.contains_key(&InflightRequests::Blocks(hash)));
            }
            assert_eq!(
                node.undo_requests(Instant::now()).1,
                if leaf_data_only { 3 } else { 0 }
            );
        }
    }

    #[tokio::test]
    async fn full_missing_undo_window_recovers_without_downloading_more_blocks() {
        let (mut node, mut requests, _dir) = node_with_blocks(PREFETCH_BLOCKS + 1);
        node.leaf_data_only = true;
        node.context.max_workers = 0;
        node.last_block_request = PREFETCH_BLOCKS as u32;
        let block = Arc::new(witness_block());
        for height in 1..=PREFETCH_BLOCKS as u32 {
            let hash = node.chain.get_block_hash(height).unwrap();
            node.blocks.insert(
                hash,
                InflightBlock {
                    peer: 0,
                    block: Some(Arc::clone(&block)),
                    aux_data: BlockAuxData::Pending,
                    processing_since: None,
                },
            );
        }
        node.peers.get_mut(&0).unwrap().services = ServiceFlags::NETWORK;
        node.peers.get_mut(&1).unwrap().state = PeerStatus::Awaiting;
        node.refill_block_requests();
        assert_eq!(node.download_headroom(), 0);
        assert_eq!(
            node.undo_requests(Instant::now()),
            (PREFETCH_BLOCKS, 0, Duration::ZERO)
        );
        assert_eq!(node.queued_blocks(), 0);
        assert!(requests.iter_mut().all(|rx| rx.try_recv().is_err()));

        node.peers.get_mut(&1).unwrap().state = PeerStatus::Ready;
        node.refill_block_requests();
        let mut requested = HashSet::new();
        while let Ok(request) = requests[1].try_recv() {
            let NodeRequest::GetBlockProof((hash, _, _, _)) = request else {
                panic!("undo recovery must not download blocks: {request:?}");
            };
            assert!(requested.insert(hash));
        }
        assert_eq!(requested.len(), PREFETCH_BLOCKS);
        assert_eq!(node.undo_requests(Instant::now()).0, 0);
        assert_eq!(node.undo_requests(Instant::now()).1, PREFETCH_BLOCKS);
        for hash in requested {
            node.attach_proof(
                UtreexoProof {
                    block_hash: hash,
                    leaf_data: Vec::new(),
                    targets: Vec::new(),
                    proof_hashes: Vec::new(),
                },
                1,
            )
            .unwrap();
        }
        assert_eq!(node.queued_blocks(), PREFETCH_BLOCKS);
        assert_eq!(node.undo_requests(Instant::now()), (0, 0, Duration::ZERO));
        node.refill_block_requests();
        assert_eq!(node.last_block_request, PREFETCH_BLOCKS as u32);
        assert_eq!(node.pending_downloads(), 0);
        assert!(requests.iter_mut().all(|rx| rx.try_recv().is_err()));
    }

    #[tokio::test]
    async fn undo_diagnostics_partition_waiting_ready_and_consumed_work() {
        let (mut node, _requests, _dir) = node_with_blocks(5);
        node.leaf_data_only = true;
        let now = Instant::now();
        let body = Arc::new(witness_block());
        let states = [
            BlockAuxData::Pending,
            BlockAuxData::InFlight {
                peer: 0,
                sent_at: now - Duration::from_secs(10),
            },
            BlockAuxData::Ready((Vec::new(), rustreexo::proof::Proof::default(), 0)),
            BlockAuxData::Ready((Vec::new(), rustreexo::proof::Proof::default(), 0)),
            BlockAuxData::Consumed,
        ];
        for (index, aux_data) in states.into_iter().enumerate() {
            let hash = node.chain.get_block_hash(index as u32 + 1).unwrap();
            node.blocks.insert(
                hash,
                InflightBlock {
                    peer: 0,
                    block: (index != 3).then(|| Arc::clone(&body)),
                    aux_data,
                    processing_since: (index == 4).then_some(now),
                },
            );
        }
        assert_eq!(node.undo_requests(now), (1, 1, Duration::from_secs(10)));
        assert_eq!(node.queued_blocks(), 1);
        assert_eq!(node.busy_workers(), 1);
        node.leaf_data_only = false;
        assert_eq!(node.undo_requests(now), (0, 0, Duration::ZERO));
    }

    #[tokio::test]
    async fn pending_undo_accepts_late_replies_but_ready_and_consumed_do_not_retry() {
        let (mut node, mut requests, _dir) = node_with_blocks(1);
        node.leaf_data_only = true;
        node.context.max_workers = 0;
        node.last_block_request = 1;
        let hash = node.chain.get_block_hash(1).unwrap();
        node.blocks.insert(
            hash,
            InflightBlock {
                peer: 0,
                block: None,
                aux_data: BlockAuxData::Pending,
                processing_since: None,
            },
        );
        let mut hints = user_request_hints();
        let reply = || {
            PeerMessages::UtreexoProof(UtreexoProof {
                block_hash: hash,
                leaf_data: Vec::new(),
                targets: Vec::new(),
                proof_hashes: Vec::new(),
            })
        };
        // Pending has no current sender assignment after a failed or disconnected request.
        node.handle_message(
            NodeNotification::FromPeer(1, reply(), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        assert!(node.blocks[&hash].aux_data.is_ready());
        node.ask_for_missed_proofs().unwrap();
        for consumed in [false, true] {
            if consumed {
                assert!(
                    node.blocks
                        .get_mut(&hash)
                        .unwrap()
                        .aux_data
                        .take_ready()
                        .is_some()
                );
            }
            node.handle_message(
                NodeNotification::FromPeer(1, reply(), Instant::now()),
                &mut hints,
            )
            .await
            .unwrap();
            node.request_missing_proof(hash).unwrap();
            node.ask_for_missed_proofs().unwrap();
            assert_eq!(node.blocks[&hash].aux_data.is_ready(), !consumed);
            assert!(!node.blocks[&hash].aux_data.is_waiting());
        }
        assert_eq!(node.context.diagnostics.ignored_undo, 2);
        node.blocks.remove(&hash);
        node.handle_message(
            NodeNotification::FromPeer(1, reply(), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        assert!(node.blocks.is_empty());
        assert_eq!(node.context.diagnostics.ignored_undo, 3);
        assert!(requests.iter_mut().all(|rx| rx.try_recv().is_err()));
    }

    #[tokio::test]
    async fn incomplete_pair_does_not_claim_a_worker_or_consume_ready_undo() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.leaf_data_only = true;
        let hash = node.chain.get_block_hash(1).unwrap();
        node.blocks.insert(
            hash,
            InflightBlock {
                peer: 0,
                block: None,
                aux_data: BlockAuxData::Ready((Vec::new(), rustreexo::proof::Proof::default(), 0)),
                processing_since: None,
            },
        );
        let mut hints = user_request_hints();
        assert!(matches!(
            node.start_processing_swiftsync(hash, 1, &mut hints),
            Err(WireError::BlockNotFound)
        ));
        assert!(node.blocks[&hash].aux_data.is_ready());
        assert_eq!(node.busy_workers(), 0);
        let entry = node.blocks.get_mut(&hash).unwrap();
        entry.block = Some(Arc::new(witness_block()));
        entry.aux_data = BlockAuxData::Pending;
        assert!(matches!(
            node.start_processing_swiftsync(hash, 1, &mut hints),
            Err(WireError::BlockProofNotFound)
        ));
        assert!(matches!(node.blocks[&hash].aux_data, BlockAuxData::Pending));
        assert_eq!(node.busy_workers(), 0);
    }

    #[tokio::test]
    async fn ready_blocks_exclude_incomplete_pairs_and_busy_workers() {
        let (mut node, _requests, _dir) = node_with_blocks(1);
        node.leaf_data_only = true;
        let block: Block = deserialize_hex(
            include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                .lines()
                .nth(1)
                .unwrap(),
        )
        .unwrap();
        let hash = block.block_hash();
        node.blocks.insert(
            hash,
            InflightBlock {
                peer: 0,
                block: None,
                aux_data: BlockAuxData::Pending,
                processing_since: None,
            },
        );
        assert_eq!(node.queued_blocks(), 0);
        node.blocks.get_mut(&hash).unwrap().block = Some(Arc::new(block));
        assert_eq!(node.queued_blocks(), 0);
        node.blocks.get_mut(&hash).unwrap().aux_data =
            BlockAuxData::Ready((Vec::new(), rustreexo::proof::Proof::default(), 0));
        assert_eq!(node.queued_blocks(), 1);
        node.blocks.get_mut(&hash).unwrap().processing_since = Some(Instant::now());
        assert_eq!(node.queued_blocks(), 0);
        let entry = node.blocks.get_mut(&hash).unwrap();
        entry.processing_since = None;
        let block = entry.block.take();
        assert_eq!(node.queued_blocks(), 0);
        let entry = node.blocks.get_mut(&hash).unwrap();
        entry.block = block;
        entry.aux_data = BlockAuxData::Pending;
        node.leaf_data_only = false;
        assert_eq!(node.queued_blocks(), 1);
    }

    #[tokio::test]
    async fn download_window_waits_for_both_block_and_undo() {
        for undo_first in [false, true] {
            let (mut node, _requests, _dir) = node_with_blocks(PREFETCH_BLOCKS * 2);
            node.leaf_data_only = true;
            node.context.max_workers = 0;
            let baseline = Instant::now() + Duration::from_secs(30);
            node.context.download_window.record_bytes(3_000, baseline);
            node.context
                .download_window
                .update(baseline, Duration::ZERO, true, 0)
                .unwrap();
            let window = node.context.download_window.limit();
            node.refill_block_requests();
            let mut hints = user_request_hints();
            let block: Block = deserialize_hex(
                include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                    .lines()
                    .nth(1)
                    .unwrap(),
            )
            .unwrap();
            let hash = block.block_hash();
            let bytes = block.total_size();
            let body = PeerMessages::Block(block);
            let undo = PeerMessages::UtreexoProof(UtreexoProof {
                block_hash: hash,
                leaf_data: Vec::new(),
                targets: Vec::new(),
                proof_hashes: Vec::new(),
            });
            let (first, second) = if undo_first {
                (undo, body)
            } else {
                (body, undo)
            };
            node.handle_message(
                NodeNotification::FromPeer(0, first, baseline + Duration::from_secs(5)),
                &mut hints,
            )
            .await
            .unwrap();
            assert_eq!(node.pending_downloads(), window);
            assert_eq!(node.last_block_request as usize, window);
            assert_eq!(node.queued_blocks(), 0);
            if !undo_first {
                // Losing an undo assignment must not release its network reservation.
                node.blocks.get_mut(&hash).unwrap().aux_data = BlockAuxData::Pending;
                assert_eq!(node.download_headroom(), 0);
            }
            node.handle_message(
                NodeNotification::FromPeer(0, second, baseline + Duration::from_secs(15)),
                &mut hints,
            )
            .await
            .unwrap();
            assert_eq!(node.pending_downloads(), window);
            assert_eq!(node.last_block_request as usize, window + 1);
            assert_eq!(node.queued_blocks(), 1);
            assert_eq!(node.context.processed_blocks, 0);
            let sample = node
                .context
                .download_window
                .update(
                    baseline + Duration::from_secs(35),
                    Duration::ZERO,
                    true,
                    window,
                )
                .unwrap();
            assert_eq!(sample.sample_bytes, bytes as u64);
            assert_eq!(sample.bytes_per_second, bytes as f64 / 30.0);
        }
    }

    #[tokio::test]
    async fn downloads_refill_and_measure_without_waiting_for_workers() {
        let (mut node, _requests, _dir) = node_with_blocks(PREFETCH_BLOCKS * 2);
        node.context.max_workers = 0;
        let baseline = Instant::now() + Duration::from_secs(30);
        node.context.download_window.record_bytes(3_000, baseline);
        node.context
            .download_window
            .update(baseline, Duration::ZERO, true, 0)
            .unwrap();
        let window = node.context.download_window.limit();
        node.refill_block_requests();
        let mut hints = user_request_hints();
        let blocks: Vec<Block> =
            include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                .lines()
                .skip(1)
                .take(17)
                .map(|hex| deserialize_hex(hex).unwrap())
                .collect();
        let downloaded_bytes: usize = blocks.iter().map(Block::total_size).sum();
        let received_at = baseline + Duration::from_secs(5);
        for block in &blocks {
            node.handle_message(
                NodeNotification::FromPeer(0, PeerMessages::Block(block.clone()), received_at),
                &mut hints,
            )
            .await
            .unwrap();
        }
        assert_eq!(node.context.processed_blocks, 0);
        assert_eq!(node.queued_blocks(), 17);
        assert_eq!(node.pending_downloads(), window);
        assert_eq!(node.last_block_request as usize, window + 17);
        assert!(!node.context.download_backpressured);
        let sample = node
            .context
            .download_window
            .update(
                baseline + Duration::from_secs(35),
                Duration::ZERO,
                true,
                window,
            )
            .unwrap();
        assert_eq!(sample.sample_bytes, downloaded_bytes as u64);
        assert_eq!(sample.bytes_per_second, downloaded_bytes as f64 / 30.0);
    }

    #[tokio::test]
    async fn full_prefetch_budget_holds_probing_until_downloads_can_resume() {
        let (mut node, _requests, _dir) = node_with_blocks(PREFETCH_BLOCKS * 2);
        node.context.max_workers = 0;
        node.refill_block_requests();
        let mut hints = user_request_hints();
        let block: Block = deserialize_hex(
            include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                .lines()
                .nth(1)
                .unwrap(),
        )
        .unwrap();
        let hash = block.block_hash();
        node.handle_message(
            NodeNotification::FromPeer(0, PeerMessages::Block(block), Instant::now()),
            &mut hints,
        )
        .await
        .unwrap();
        assert_eq!(node.unprocessed_blocks(), PREFETCH_BLOCKS);
        assert_eq!(node.queued_blocks(), 1);
        assert_eq!(node.download_headroom(), 0);
        assert!(node.context.download_backpressured);
        let window = node.context.download_window.limit();
        node.update_download_window();
        assert_eq!(node.context.download_window.phase(Instant::now()), "hold");
        assert_eq!(node.context.download_window.limit(), window);

        // Releasing a processed entry admits a replacement without growing the budget.
        node.blocks.remove(&hash);
        node.refill_block_requests();
        assert_eq!(node.last_block_request as usize, PREFETCH_BLOCKS + 1);
        assert_eq!(node.pending_downloads(), window);
        assert_eq!(node.unprocessed_blocks(), PREFETCH_BLOCKS);
        node.update_download_window();
        assert_eq!(
            node.context.download_window.phase(Instant::now()),
            "baseline"
        );
    }

    #[tokio::test]
    async fn fills_the_window_and_waits_for_a_shrunken_window_to_drain() {
        let initial_window = DownloadWindow::default().limit();
        let (mut node, _requests, _dir) = node_with_blocks(initial_window * 2);
        // One available peer can fill the global window without a separate per-peer limit.
        node.peers.retain(|&id, _| id == 0);
        node.refill_block_requests();
        assert_eq!(node.unprocessed_blocks(), initial_window);
        assert_eq!(node.last_block_request as usize, initial_window);
        assert_eq!(node.download_headroom(), 0);

        // Free one batch while the rest of the window is still outstanding.
        let completed: Vec<_> = node.inflight.keys().take(5).cloned().collect();
        for request in completed {
            if let InflightRequests::Blocks(hash) = request {
                node.blocks.remove(&hash);
            }
            node.inflight.remove(&request);
        }
        node.refill_block_requests();
        assert_eq!(node.unprocessed_blocks(), initial_window);
        assert_eq!(node.last_block_request as usize, initial_window + 5);

        let now = Instant::now() + Duration::from_secs(30);
        node.context.download_window.record_bytes(3_000, now);
        node.context
            .download_window
            .update(now, Duration::ZERO, true, initial_window)
            .unwrap();
        let smaller_window = node.context.download_window.limit();
        assert!(smaller_window < initial_window);
        // The first probe shrinks the window without cancelling existing downloads.
        node.refill_block_requests();
        assert_eq!(node.unprocessed_blocks(), initial_window);
        assert_eq!(node.last_block_request as usize, initial_window + 5);

        // No sample is produced while the old requests still exceed the cap.
        let now = now + Duration::from_secs(60);
        assert!(
            node.context
                .download_window
                .update(now, Duration::ZERO, true, initial_window)
                .is_none()
        );
        let completed: Vec<_> = node
            .inflight
            .keys()
            .take(initial_window - smaller_window + 5)
            .cloned()
            .collect();
        for request in completed {
            if let InflightRequests::Blocks(hash) = request {
                node.blocks.remove(&hash);
            }
            node.inflight.remove(&request);
        }
        node.refill_block_requests();
        assert_eq!(node.unprocessed_blocks(), smaller_window);
        assert_eq!(node.last_block_request as usize, initial_window + 10);

        // Draining starts settling; only the following full sample can reject the trial.
        assert!(
            node.context
                .download_window
                .update(now, Duration::ZERO, true, smaller_window)
                .is_none()
        );
        let now = now + Duration::from_secs(35);
        node.context
            .download_window
            .update(now, Duration::ZERO, true, smaller_window)
            .unwrap();
        assert_eq!(node.context.download_window.limit(), initial_window);
        node.refill_block_requests();
        assert_eq!(node.unprocessed_blocks(), initial_window);
        assert_eq!(
            node.last_block_request as usize,
            initial_window + 10 + initial_window - smaller_window
        );
    }

    #[tokio::test]
    async fn refill_stops_at_the_stop_height_or_when_no_peers_are_available() {
        let (mut node, _requests, _dir) = node_with_blocks(175);
        node.peers.clear();
        node.refill_block_requests();
        assert_eq!(node.last_block_request, 0);
        assert!(node.inflight.is_empty());

        let (mut node, _requests, _dir) = node_with_blocks(175);
        node.context.stop_height = 17;
        node.refill_block_requests();
        assert_eq!(node.last_block_request, 17);
        assert_eq!(node.unprocessed_blocks(), 17);
        node.refill_block_requests();
        assert_eq!(node.unprocessed_blocks(), 17);
    }

    #[tokio::test]
    async fn missed_requests_at_stop_height_survive_unavailable_peers() {
        for leaf_data_only in [false, true] {
            let (mut node, mut requests, _dir) = node_with_blocks(17);
            node.leaf_data_only = leaf_data_only;
            node.refill_block_requests();
            assert_eq!(node.last_block_request, 17);
            for receiver in &mut requests {
                while receiver.try_recv().is_ok() {}
            }

            let hashes: Vec<_> = [1, 3, 7]
                .map(|height| node.chain.get_block_hash(height).unwrap())
                .into();
            for hash in &hashes {
                node.inflight.remove(&InflightRequests::Blocks(*hash));
                node.blocks.get_mut(hash).unwrap().aux_data = BlockAuxData::Pending;
            }
            for peer in node.peers.values_mut() {
                peer.state = PeerStatus::Awaiting;
            }
            assert!(node.ask_for_missed_blocks().is_err());
            if leaf_data_only {
                node.ask_for_missed_proofs().unwrap();
                assert!(hashes.iter().all(|hash| matches!(
                    node.blocks[hash].aux_data,
                    BlockAuxData::Pending
                )));
            }
            assert_eq!(node.unprocessed_blocks(), 17);

            node.peers.get_mut(&1).unwrap().state = PeerStatus::Ready;
            node.ask_for_missed_blocks().unwrap();
            if leaf_data_only {
                node.ask_for_missed_proofs().unwrap();
            }
            let mut retried_blocks = HashSet::new();
            let mut retried_proofs = HashSet::new();
            while let Ok(request) = requests[1].try_recv() {
                match request {
                    NodeRequest::GetBlock(hashes, _) => retried_blocks.extend(hashes),
                    NodeRequest::GetBlockProof((hash, _, _, mask)) => {
                        assert_eq!(deserialize::<u8>(&serialize(&mask)).unwrap(), 4);
                        retried_proofs.insert(hash);
                    }
                    other => panic!("unexpected request: {other:?}"),
                }
            }
            assert_eq!(retried_blocks, hashes.iter().copied().collect());
            assert_eq!(
                retried_proofs,
                if leaf_data_only {
                    hashes.iter().copied().collect()
                } else {
                    HashSet::new()
                }
            );
            assert_eq!(node.last_block_request, 17);
            node.ask_for_missed_blocks().unwrap();
            assert!(requests[1].try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn duplicate_block_responses_are_counted_once() {
        for first_peer in [0, 1] {
            let (mut node, _requests, _dir) = node_with_blocks(1);
            let block: Block = deserialize_hex(
                include_str!("../../../../floresta-chain/testdata/mainnet_blocks.txt")
                    .lines()
                    .nth(1)
                    .unwrap(),
            )
            .unwrap();
            let hash = block.block_hash();
            let block_bytes = block.total_size();
            node.context.stop_height = 1;
            node.last_block_request = 1;
            node.context.stump_updater = Some(StumpUpdater::spawn(Stump::new(), 0, 1));
            node.inflight
                .insert(InflightRequests::Blocks(hash), (1, Instant::now()));
            let mut hints = Hintsfile::from_reader(
                &mut &include_bytes!("../tests/test_data/bitcoin.hints")[..],
            )
            .unwrap();

            for peer in [first_peer, 1 - first_peer, first_peer] {
                node.handle_message(
                    NodeNotification::FromPeer(
                        peer,
                        PeerMessages::Block(block.clone()),
                        Instant::now(),
                    ),
                    &mut hints,
                )
                .await
                .unwrap();
            }
            let result = timeout(Duration::from_secs(10), node.node_rx.recv())
                .await
                .unwrap()
                .unwrap();
            node.handle_message(result, &mut hints).await.unwrap();
            // A late transfer may finish after validation and must not count twice.
            node.handle_message(
                NodeNotification::FromPeer(first_peer, PeerMessages::Block(block), Instant::now()),
                &mut hints,
            )
            .await
            .unwrap();
            assert_eq!(node.context.processed_blocks, 1);
            assert!(node.blocks.is_empty());
            assert!(node.inflight.is_empty());
            assert_eq!(node.peers[&0].banscore, 0);
            assert_eq!(node.peers[&1].banscore, 0);
            let sample = node
                .context
                .download_window
                .update(
                    Instant::now() + Duration::from_secs(30),
                    Duration::ZERO,
                    true,
                    0,
                )
                .unwrap();
            assert_eq!(sample.sample_bytes, block_bytes as u64);
        }
    }
}
