#!/usr/bin/env python3
"""Summarize observed outstanding wire requests in Floresta DEBUG text logs.

Usage: python3 contrib/log_inflight.py debug.log [rotated-newer.log ...]
       cat debug.log | python3 contrib/log_inflight.py -

Read files oldest first, from one daemon session. Output describes the end of
input, not live node state. DEBUG logging must include p2p_wire::peer.
Writes are attempted sends, not acknowledgements. Missing/rotated log records,
unlogged disconnections and retries can leave stale entries. This is NOT an
exact reconstruction of the node's inflight map. In particular, getdata and
getcfilters batch sizes/hashes aren't logged with a peer, so their completion
cannot be inferred. Their rows remain until a logged disconnect, with response
counts shown for diagnosis. Adjacent Handling-node-request lines are deliberately
not associated with writes: concurrent peers can interleave them.
"""

import argparse
import collections
import fileinput
import re
import sys

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
EVENT = re.compile(r"\b(Writing|Received) (\w+) (?:to|from) peer (\d+)\b")
CLOSED = re.compile(r"\bPeer (\d+) connection loop closed:|\bPeer disconnected: (\d+)\b")
# One response per request; queues avoid treating one response as all completions.
REPLIES = {"headers": "getheaders", "addr": "getaddr", "addrv2": "getaddr",
           "cfheaders": "getcfheaders", "pong": "ping", "uproof": "getuproof"}
BATCH_REPLIES = {"block": "getdata", "tx": "getdata", "notfound": "getdata",
                 "cfilter": "getcfilters"}
REQUESTS = set(REPLIES.values()) | set(BATCH_REPLIES.values())


def summarize(lines):
    pending = collections.defaultdict(collections.deque)
    responses = collections.Counter()
    matched = 0
    for number, raw in enumerate(lines, 1):
        line = ANSI.sub("", raw)
        closed = CLOSED.search(line)
        if closed:
            peer = int(closed.group(1) or closed.group(2))
            for key in list(pending):
                if key[0] == peer:
                    del pending[key]
                    responses.pop(key, None)
            continue
        event = EVENT.search(line)
        if not event:
            continue
        matched += 1
        direction, command, peer = event.groups()
        peer = int(peer)
        if direction == "Writing" and command in REQUESTS:
            pending[peer, command].append(number)
        elif direction == "Received":
            request = REPLIES.get(command)
            if request and pending.get((peer, request)):
                pending[peer, request].popleft()
            request = BATCH_REPLIES.get(command)
            if request and pending.get((peer, request)):
                responses[peer, request] += 1
    return pending, responses, matched


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="Text logs oldest first; '-' for stdin")
    args = parser.parse_args()
    try:
        with fileinput.input(files=args.logs, encoding="utf-8", errors="replace") as lines:
            pending, responses, matched = summarize(lines)
    except OSError as exc:
        parser.exit(1, f"{exc}\n")
    print("Observed wire requests at end of input (not an exact inflight map):")
    print(f"{'PEER':>6}  {'REQUEST':<16} {'SENDS':>6} {'REPLIES':>7} {'FIRST LINE':>10}  STATUS")
    for (peer, command), queue in sorted(pending.items()):
        if not queue:
            continue
        batch = command in BATCH_REPLIES.values()
        status = "batch completion unknown" if batch else "no matching reply observed"
        count = str(responses[peer, command]) if batch else "-"
        print(f"{peer:6}  {command:<16} {len(queue):6} {count:>7} {queue[0]:10}  {status}")
    if not any(pending.values()):
        print("No outstanding supported requests observed; this does not prove the node is idle.")
    print("Warning: getdata/getcfilters counts are sends, NOT outstanding blocks/filters. "
          "Unlogged lifecycle events are not reconstructed.", file=sys.stderr)
    if not matched:
        print("Warning: no peer wire DEBUG records found; check log level/format.", file=sys.stderr)


if __name__ == "__main__":
    main()
