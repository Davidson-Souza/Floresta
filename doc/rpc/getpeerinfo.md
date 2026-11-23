# `getpeerinfo`

Returns general information about the peers we are currently connected to.

## Usage

### Synopsis

```bash
floresta-cli getpeerinfo
```

### Examples

```bash
# Get information about connected peers
floresta-cli getpeerinfo
```

## Arguments

This command takes no arguments.

## Returns

### Ok Response

Returns a JSON array of objects, each representing a connected peer with the following fields:

- `id` - (numeric) This peer's unique identifier in the node's peer manager. This is useful for commands like `disconnectnode` which can target a peer by its ID.
- `addr` - (string) The network address and port for this peer (e.g., "192.168.1.5:8333"). This helps identify where the connection is established.
- `services` - (string) A 16-character hexadecimal bitfield with the services this peer advertises (e.g., "0000000000000c09"). This indicates what capabilities the peer supports and what data we can request from them.
- `servicesnames` - (array of strings) Human-readable names for the recognized services this peer advertises (e.g., "NETWORK", "WITNESS", "P2P_V2"). Unknown service bits are still represented in `services`.
- `relaytxes` - (boolean) Whether mempool transaction relay is enabled with this peer. Always `false` in Floresta, since Floresta does not track per-peer transaction relay preferences.
- `version` - (numeric) The P2P protocol version this peer advertised in its `version` message (e.g., 70016).
- `subver` - (string) The user agent (subversion) string the peer sent in its version message (e.g., `/Satoshi:31.0.0/`).
- `inbound` - (boolean) Whether this peer connection is inbound. Always `false` in Floresta, since Floresta does not accept inbound P2P connections.
- `bip152_hb_to` - (boolean) Whether we selected this peer as a BIP152 high-bandwidth compact block relay peer. Always `false` in Floresta, since this relay mode is not implemented.
- `bip152_hb_from` - (boolean) Whether this peer selected us as a BIP152 high-bandwidth compact block relay peer. Always `false` in Floresta, since this relay mode is not implemented.
- `initial_height` - (numeric) The block height this peer reported when the connection was first established. This may differ from the current chain tip if the peer has not announced new blocks since connecting.
- `timeoffset` - (numeric) The peer time offset in seconds, computed from the peer's version message timestamp.
- `connection_type` - (string) The connection type of this peer. Possible values are:
    * `"outbound-full-relay"` - a regular outbound peer used to relay transactions, addresses, and blocks.
    * `"block-relay-only"` - a peer used to relay blocks, but not transactions or addresses. Floresta also reports successful stale-tip extra peers this way, matching Bitcoin Core's public connection kind.
    * `"manual"` - a peer explicitly requested by the user through `addnode`.
    * `"feeler"` - a short-lived connection used to test whether a known peer is reachable.
    * `"addr-fetch"` - a short-lived connection used to solicit addresses from a peer.
- `state` - (string) The current state of this peer. Can be "Ready" (fully handshaked and active), "Awaiting" (still establishing connection), or "Banned" (connection rejected/dropped).
- `permissions` - (array of strings) Special permissions granted to this peer. Always empty in Floresta, since Floresta does not implement Bitcoin Core's peer permission system.
- `transport_protocol_type` - (string) The transport protocol used to communicate with the peer (e.g., "v1" or "v2").

### Error Enum

* `JsonRpcError::Node` - If there is an internal node error preventing the retrieval of peer information (e.g., "Failed to get peer information").

## Notes

- This RPC method has a direct equivalent in Bitcoin Core. However, Floresta's `getpeerinfo` is a more lightweight version that currently returns a subset of essential connection and state information, whereas Bitcoin Core provides extensive additional telemetry (like bytes sent/received, ping times, etc.).
- Floresta does not accept inbound P2P connections, so it does not report an `"inbound"` connection kind.
- `"block-relay-only"` is also used for peers kept only for block relay after helping Floresta learn about a new chain tip.
