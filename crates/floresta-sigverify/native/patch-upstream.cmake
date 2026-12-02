# Local consensus correction for the pinned upstream, not a general source patcher.
# BIP340 permits s=0; only s>=n is noncanonical. The shim exclusively constructs
# SchnorrSignature with parse_strict (never the sentinel-producing from_bytes).
# Rejecting zero would introduce a consensus rule not present in Bitcoin.
set(source "${UPSTREAM_SOURCE}/src/cpu/src/schnorr.cpp")
file(READ "${source}" text)
string(FIND "${text}" "FLORESTA_BIP340_ZERO_ALLOWED" patched)
if(patched EQUAL -1)
    string(REGEX MATCHALL "if \\(sig\\.s\\.is_zero\\(\\)\\) return false" checks "${text}")
    list(LENGTH checks check_count)
    if(NOT check_count EQUAL 4)
        message(FATAL_ERROR "Pinned Schnorr verification source changed")
    endif()
    string(REPLACE "if (sig.s.is_zero()) return false;"
        "/* FLORESTA_BIP340_ZERO_ALLOWED: strict parsing already checked s < n. */"
        text "${text}")
    string(FIND "${text}" "Scalar::parse_bytes_strict_nonzero(data64 + 32, s_val)" strict)
    if(strict EQUAL -1)
        message(FATAL_ERROR "Pinned Schnorr strict parser changed")
    endif()
    string(REPLACE "Scalar::parse_bytes_strict_nonzero(data64 + 32, s_val)"
        "Scalar::parse_bytes_strict(data64 + 32, s_val)" text "${text}")
    file(WRITE "${source}" "${text}")
endif()

# An environment-selected lane implementation has its own nonzero restrictions.
# Keep this audited consensus build on the typed CPU batch algorithm regardless
# of UFSECP_LANES; no global runtime selection or unaudited GPU hook is used.
set(source "${UPSTREAM_SOURCE}/src/cpu/src/batch_verify.cpp")
file(READ "${source}" text)
string(FIND "${text}" "FLORESTA_CPU_BATCH_ONLY" patched)
if(patched EQUAL -1)
    string(FIND "${text}" "return lanes::lane_verify_backend();" selector)
    if(selector EQUAL -1)
        message(FATAL_ERROR "Pinned batch backend selector changed")
    endif()
    string(REPLACE "return lanes::lane_verify_backend();"
        "return LaneBackend::None; // FLORESTA_CPU_BATCH_ONLY" text "${text}")
    file(WRITE "${source}" "${text}")
endif()

# The upstream CSPRNG aborts the process on OS failure. Route just this public
# batch operation through a fallible Rust getrandom callback instead; the C++
# exception is caught by the shim and returned as VerificationError.
string(FIND "${text}" "FLORESTA_FALLIBLE_RANDOM" patched)
if(patched EQUAL -1)
    set(original "secp256k1::detail::csprng_fill(csprng_rand, sizeof(csprng_rand));")
    string(FIND "${text}" "${original}" random_call)
    if(random_call EQUAL -1)
        message(FATAL_ERROR "Pinned batch randomness call changed")
    endif()
    string(REPLACE "${original}"
        "if (floresta_ultrafast_random(csprng_rand, sizeof(csprng_rand)) != 0) throw std::runtime_error(\"OS randomness unavailable\");"
        text "${text}")
    set(text "#include <cstddef>\n#include <stdexcept>\nextern \"C\" int floresta_ultrafast_random(unsigned char*, std::size_t); // FLORESTA_FALLIBLE_RANDOM\n${text}")
    file(WRITE "${source}" "${text}")
endif()
