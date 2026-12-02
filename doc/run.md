# Running Floresta

After building, florestad and floresta-cli will be available in the target directory. You can run the full node with
```bash
./target/release/florestad
# or, if you installed it with cargo install
florestad
```

You may run it as a background process with the `--daemon` flag.

```bash
florestad --daemon
```

This will start the full node, and you can connect to it with an Electrum wallet or with the `floresta-cli` tool.

```bash
floresta-cli getblockchaininfo
```

For more information on how to use the `floresta-cli` tool, you can check the [API documentation](https://github.com/getfloresta/Floresta/blob/master/bin/floresta-cli/README.md).

### Swift Sync

Floresta implements an IBD speedup technique called [Swift Sync](https://gist.github.com/RubenSomsen/a61a37d14182ccd78760e477c78133cd). This will reduce the mount of data downloaded  considerably, and allow
better usage of the available bandwidth. However, a small file called hintsfile is need to make Swift Sync possible. This file should exist inside the datadir, named `bitcoin.hints` [^1]. On a UNIX system,
you can:

```bash
mkdir ~/.floresta
curl -fL https://hints.lab.vinteum.org/bitcoin -o ~/.floresta/bitcoin.hints
florestad --no-assume-utreexo
```

Swift Sync uses the AssumeValid optimization only when the configured AssumeValid
block is on the best chain and covers the entire hints range. Otherwise, including
when AssumeValid is disabled, it downloads witness blocks and their undo data
concurrently. Undo data is requested from Utreexo peers using leaf-only `getuproof`
messages, without proof hashes or targets.

Full-validation Swift Sync uses the normal transaction checks and Bitcoin Kernel
script verification. Its aggregate commits to each spent outpoint, amount, creation
height, coinbase status, and scriptPubKey. Blocks can be validated in any height
order once both the block and undo data arrive; accumulator additions are applied
in height order.

Undo data is authenticated by the final aggregate, not by an individual inclusion
proof. Swift Sync commits its result only after the aggregate and supply checks
pass. Invalid undo data or a failed final check causes a fallback to ordinary
Utreexo proof sync without invalidating headers based on unauthenticated undo data.

Swift Sync continuously refills an adaptive window of incomplete downloads,
balancing requests across eligible peers by outstanding work and response latency.
In full-validation mode, a slot stays occupied until both the block body and undo
data arrive, including while a timed-out or disconnected undo request awaits retry.
The controller counts the block's bytes once, when the second required input arrives,
so fast block downloads cannot hide slow undo downloads (or vice versa). Observation
timing uses the slower median latency of block and archive providers. AssumeValid
mode still measures block bodies alone. Queued blocks and active validation workers
do not occupy network slots. The window can shrink without cancelling existing downloads.

A separate prefetch budget holds at most 2,000 blocks plus the worker count across
outstanding downloads, incomplete block/undo pairs, queued blocks, and active workers.
Downloads refill on arrival and after worker completion to keep work queued without
unbounded buffering. When this budget throttles downloads, the controller discards
the throughput comparison instead of treating CPU delays as a network slowdown.
Missing undo remains part of the network window, not CPU backpressure.

Timed-out requests are retried during maintenance, and disconnected peers' work
is reassigned when a replacement is available. If no suitable peer is available,
requests remain pending rather than being discarded. Missing block and undo
requests are recovered even after the download cursor reaches the hints' stop
height or the window is full; older unfinished blocks must still be validated
before Swift Sync can finish. A failed retry does not prevent other outstanding
requests from being retried.

A bad transaction Merkle root or witness commitment rejects the received block
body, not its header. Both full-validation and AssumeValid Swift Sync retain
the hints and retry the block after rejecting its supplying peer, rather than
aborting the session. Other full-validation failures still fall back to proof
sync when unauthenticated undo data could be responsible.

Full-validation Swift Sync requests historical undo data only from peers advertising
`UTREEXO_ARCHIVE`, including retries after timeouts or disconnections. `UTREEXO`
alone does not promise undo data for old blocks. Swift Sync seeks archive peers
and protects them from slow-peer rotation; without one, undo work stays pending
instead of falling back to a non-archive provider. Ordinary near-tip proof
requests continue to require `UTREEXO`.

User requests remain available during Swift Sync. Local requests such as
`getpeerinfo` do not depend on download-window capacity, and user-requested
network fetches have a separate inflight limit. Block replies retain witnesses
even during AssumeValid sync and do not consume blocks still needed by sync
workers. Cancelling a user request does not discard the corresponding sync block.

The `SwiftSync download`, `SwiftSync diagnostics`, and `SwiftSync peers` log
entries report the current window, pending downloads, response ages, and
throughput. Socket-read rates include protocol traffic and duplicate transfers.
`download_throughput` (formerly `useful_throughput`) measures block bytes whose
required downloads have completed, before validation; it is not the sum of block
and undo wire bytes. `waiting_blocks` includes blocks missing either required input.
`processed_block_mbps` remains a separate validation-throughput diagnostic and does
not control the download window.
The `ready_blocks` field (formerly `queued_blocks`) counts downloaded blocks
waiting for a validation worker, excluding blocks already assigned to workers.
Full-validation Swift Sync requires both the block and undo data to be present;
AssumeValid Swift Sync does not require undo data.

`SwiftSync undo` reports `received_undo` replies, `received_undo_leaves` leaf
entries, and `ignored_undo` unsolicited replies during each diagnostics interval.
Received counts include ignored replies; an empty undo reply still counts as one
reply. `inflight_undo` counts requests successfully dispatched to a peer, and
`oldest_undo_request_secs` measures their age. `pending_undo` counts queued undo
requests awaiting an eligible peer or a successful send. `waiting_undo` is their
sum, including blocks still downloading but excluding active workers and
AssumeValid sessions. `archive_peers` counts ready, usable `UTREEXO_ARCHIVE` peers.

Each buffered block owns its auxiliary-data state: queued request, inflight
request, ready data, or data transferred to validation. Failed sends, timeouts,
and disconnections retain queued request intent; receiving data replaces that
intent rather than relying on a separate request table. New archive peers drain
the queue even when the block-download window is full. Ready and worker-owned
data are not requested again.

Full-validation Swift Sync pauses new block batches while no ready archive peer
is available. Already admitted blocks remain reserved and retryable. A real
network request cannot remain inflight without a peer; `pending_undo` makes this
condition explicit instead of reporting disconnected assignments as inflight.

### Experimental Rust script validation

The `experimental-script` Cargo feature adds an opt-in Rust Bitcoin Script
interpreter with CPU UltraFastSecp signature batching. **This is an unaudited
consensus-critical experiment, not a production validator. Use a separate,
disposable data directory.** Building the feature alone does not activate it;
libbitcoinkernel remains the default script validator.

```bash
cargo build -p florestad --profile release-with-debug --features experimental-script
./target/release-with-debug/florestad \
  --experimental-script --assume-valid 0 --no-assume-utreexo --no-backfill \
  --data-dir /absolute/path/to/disposable-floresta-data
```

The native dependency needs CMake 3.18 or newer and a C/C++20 toolchain. Its first
build downloads an exact, SHA256-checked UltraFastSecp source revision; subsequent
builds reuse CMake's cache. The native shim and guarded upstream compatibility
patches are documented in `crates/floresta-sigverify`. No GPU runtime is required.

With the flag enabled, Rust handles legacy/P2SH, SegWit-v0, and Taproot input
authorization. Existing transaction, UTXO, block, and activation rules remain in
Floresta. Signature outcomes stay deferred through stack moves and duplication;
operations that need their value, including conditional branches, resolve them
before execution continues. In full Swift Sync, execution workers return owned
signature obligations and immediately become available for another block.
`floresta-node` owns the signature coordinator; neither execution workers nor the
network event loop wait for final signature results. Ordinary synchronous
transaction-validation APIs still wait before returning success.

The coordinator reserves at most 64 blocks across execution, submission, and
pending verification. Exhausted admission pauses new dispatch without blocking
the event loop. Awaiting-signature blocks still consume the bounded prefetch
budget, but are neither busy execution workers nor ready-to-execute blocks.
Backend queue backpressure is handled by the coordinator's dedicated dispatcher.

The first transaction verification failure is reported directly to the node;
its reservation remains held until outstanding checks drain. Success requires
every transaction's checks to complete. Only then may the node apply the block's
aggregate, supply, and accumulator contributions, remove its hints, increment
validated progress, or finish sync. Session identities reject stale completions
after an abort or session replacement. No provisional result is accepted as a
validated block.

An invalid nonempty legacy or SegWit-v0 signature can legitimately produce false:
`NULLFAIL` is not general block consensus. Multisig therefore preserves ordered
signature/key matching rather than requiring all candidate pairs to verify.
Tapscript's mandatory nonempty-signature failure rule is enforced even when its
result is dropped.

The bounded pool uses at most eight CPU workers, groups up to 1,024 checks per
native batch, and waits at most 500 microseconds to collect an underfull batch.
The backend interface permits a future GPU implementation, but only CPU
verification is implemented. Large Schnorr batches receive deterministic
individual confirmation after the aggregate check; no probabilistic aggregate
result alone authorizes a transaction. This extra work means batching does not
imply a speedup.

Validator selection is immutable and process-wide; embedded nodes in the same
process must agree. AssumeValid still skips scripts when applicable, so use
`--assume-valid 0` for this experiment. Switching validators does not revalidate
previously accepted chainstate.

## TLS

By default, `florestad` will run an Electrum server without encryption, but you can add TLS encryption to Electrum communication:

Manually create the TLS private key and certificate before running. These must be PKCS#8-encoded:

```bash
openssl genpkey -algorithm RSA -out key.pem -pkeyopt rsa_keygen_bits:2048

openssl req -x509 -new -key key.pem -out cert.pem -days 365 -subj "/CN=localhost"

florestad --enable-electrum-tls --tls-key-path=<privkey_path> --tls-cert-path=<cert_path>
```

Or have Floresta generate them for you:

```bash
florestad --enable-electrum-tls --generate-cert
```

> Be aware that self-signed certificates do not inherently protect against
man-in-the-middle (MITM) attacks because they
[lack validation from a trusted Certificate Authority (CA)](https://security.stackexchange.com/questions/264247/man-in-the-middle-attack-only-affects-tls-certs-with-unqualified-subject-names).

## Assume Utreexo

If you want to start your node and get up and running quickly, you can use the Assume Utreexo feature. This is enabled by default, but you can disable it with the `--no-assume-utreexo` flag.

```bash
florestad --no-assume-utreexo
```

## Backfill

After the node starts it will validate everything in the background, downloading blocks from genesis to the assumed height, validating them and compare with the provided value. This way, you can start using the node right away, but still validate everything. This option, however, will take some time to complete, using a lot of CPU and bandwidth.

This is the default behavior of the `florestad` if no flags are provided. You can disable it using:

```bash
florestad --no-backfill
```

## Compact Filters

Floresta supports compact block filters, which can be used to scan for transactions in a block without downloading the entire block. By default, the node will download filters for all blocks. You can also use the `--filters-start-height` flag to specify the block height that you want to start downloading the filters from. This is useful if you want to download only the filters for a specific range of blocks.

```bash
florestad --filters-start-height 800000
```

To disable compact block filters, start the node with the `--no-cfilters` flag. This will prevent the node from downloading filters.

```bash
florestad --no-cfilters
```

## Getting Help

You can get a list of all the available commands by running

```bash
floresta-cli help
```

and you can get the cli parameters by running
```bash
floresta-cli help <command>
```

## Wallet

Floresta comes with a watch-only wallet that you can use to track your transactions. You just need to provide the wallet
information, either as a configuration file or as a command line argument. See the [sample configuration file](../contrib/config.toml.sample) for an example config. Floresta supports SLIP-132 extended public keys (xpubs) and output descriptors. You can add new wallets to follow at any time, just
call the `rescanblockchain` rpc after adding the wallet.

You can add new descriptors to the wallet with the `loaddescriptor` rpc.

```bash
floresta-cli loaddescriptor "wpkh(xpub6CFy3kRXorC3NMTt8qrsY9ucUfxVLXyFQ49JSLm3iEG5gfAmWewYFzjNYFgRiCjoB9WWEuJQiyYGCdZvUTwPEUPL9pPabT8bkbiD9Po47XG/<0;1>/*)"
```

The rescan assumes that you have compact block filters for the blocks that you're scanning. You can either download all the filters
(about 11GB on mainnet) or, if you know the block range that you're interested in, you can download only the filters for that range
using the `--filters-start-height` option. Let's you know that none of your wallets are older than block 800,000. Just start the node with.

```bash
./target/release/florestad --filters-start-height 800000
```

if you add a wallet and want to rescan the blocks from 800,000 to the current height, you can use the `rescanblockchain` rpc.

```bash
floresta-cli rescanblockchain 800000
```

Once you have a transaction cached in your watch-only, you can use either the rpc or integrated electrum server to retrieve information about your wallet. You can use wallets like Electrum or Sparrow to connect to your node and retrieve information about your wallet. Just connect with the server running at `127.0.0.1:50001:t`. On electrum you may want to use the `--oneserver` flag to connect to a single server, for better privacy.

## Using `tokio console`

[tokio-console](https://github.com/tokio-rs/console) is an utility from the `tokio` project that let's you inspect all running tasks, with a tool reminiscent of `htop`. You can navigate through each task, see how often it runs, for how long, and which resources are being used. To use it, you must compile `floresta` with the following configuration

```bash
RUSTFLAGS='--cfg tokio_unstable' cargo build --release --bin florestad --features tokio-console
```

Then you just need to install and run `tokio-console`, you can use `cargo` for that

```bash
cargo install tokio-console
tokio-console
```

You should see something like this:

![Screenshot_2025-06-23_20-35-03](https://github.com/user-attachments/assets/f89a5898-a531-4aa3-ade4-5feb27c5197b)

The main screen shows all the tasks that were spawned, how many time it woken up, how long did it run, wait or blocked.

![Screenshot_2025-06-23_20-35-25](https://github.com/user-attachments/assets/4697ca9c-5283-4d89-a129-51ff5e2e9b45)

This is the resource tab, it shows all resources that `tokio` is managing (locks, files, sockets, channels...). You can toggle this view by pressing `r`, and go back to tasks by pressing `t`.

![Screenshot_2025-06-23_20-35-44](https://github.com/user-attachments/assets/e05bf099-87a7-422b-ae3e-d1326941a688)

This shows some info about one specific task, like a histogram of CPU usage (you can toggle this by pressing ENTER while on the main screen)

[^1] If you are using a network other than mainnet, use <network_name>.hints instead e.g., `signet.hints`.
