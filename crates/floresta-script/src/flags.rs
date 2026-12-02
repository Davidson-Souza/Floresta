//! Bitcoin Core script verification flag bit assignments.
//!
//! Consensus activation is the caller's responsibility. In particular LOW_S,
//! STRICTENC, NULLFAIL and MINIMALDATA are not legacy/v0 block consensus rules.

pub const P2SH: u32 = 1 << 0;
pub const STRICTENC: u32 = 1 << 1;
pub const DERSIG: u32 = 1 << 2;
pub const LOW_S: u32 = 1 << 3;
pub const NULLDUMMY: u32 = 1 << 4;
pub const SIGPUSHONLY: u32 = 1 << 5;
pub const MINIMALDATA: u32 = 1 << 6;
pub const DISCOURAGE_UPGRADABLE_NOPS: u32 = 1 << 7;
pub const CLEANSTACK: u32 = 1 << 8;
pub const CHECKLOCKTIMEVERIFY: u32 = 1 << 9;
pub const CHECKSEQUENCEVERIFY: u32 = 1 << 10;
pub const WITNESS: u32 = 1 << 11;
pub const DISCOURAGE_UPGRADABLE_WITNESS_PROGRAM: u32 = 1 << 12;
pub const MINIMALIF: u32 = 1 << 13;
pub const NULLFAIL: u32 = 1 << 14;
pub const WITNESS_PUBKEYTYPE: u32 = 1 << 15;
pub const CONST_SCRIPTCODE: u32 = 1 << 16;
pub const TAPROOT: u32 = 1 << 17;
pub const DISCOURAGE_UPGRADABLE_TAPROOT_VERSION: u32 = 1 << 18;
pub const DISCOURAGE_OP_SUCCESS: u32 = 1 << 19;
pub const DISCOURAGE_UPGRADABLE_PUBKEYTYPE: u32 = 1 << 20;
pub const ALL: u32 = (1 << 21) - 1;
