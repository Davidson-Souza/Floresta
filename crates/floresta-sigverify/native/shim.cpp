#include <secp256k1/batch_verify.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace {
constexpr std::size_t max_batch = 1024;
// This cutoff is audited against the pinned batch_verify.cpp. Above it, Schnorr
// aggregate verification is probabilistic, so acceptance needs a deterministic
// identify-invalid pass. Below it, upstream already verifies every signature.
constexpr std::size_t schnorr_individual_cutoff = 27;

struct Check {
    std::uint8_t kind;
    std::uint8_t message[32];
    std::uint8_t signature[64];
    std::uint8_t public_key[33];
};
static_assert(sizeof(Check) == 130);

struct Context {
    std::vector<secp256k1::ECDSABatchEntry> ecdsa;
    std::vector<secp256k1::SchnorrBatchEntry> schnorr;
    std::vector<std::size_t> ecdsa_positions;
    std::vector<std::size_t> schnorr_positions;
    std::vector<std::size_t> invalid;

    Context() {
        ecdsa.reserve(max_batch);
        schnorr.reserve(max_batch);
        ecdsa_positions.reserve(max_batch);
        schnorr_positions.reserve(max_batch);
        invalid.reserve(max_batch);
    }
};

// Decode exactly the compressed SEC encoding, without constructing unnecessary
// signing or cached single-signature verification tables.
bool parse_point(const std::uint8_t* encoded, secp256k1::fast::Point& point) {
    using secp256k1::fast::FieldElement;
    if (encoded[0] != 2 && encoded[0] != 3) return false;
    FieldElement x;
    if (!FieldElement::parse_bytes_strict(encoded + 1, x)) return false;
    const auto square = x.square() * x + FieldElement::from_uint64(7);
    auto y = square.sqrt();
    if (!(y.square() == square)) return false;
    if ((y.limbs()[0] & 1) != (encoded[0] & 1)) y = FieldElement::zero() - y;
    point = secp256k1::fast::Point::from_affine(x, y);
    return !point.is_infinity();
}
}

extern "C" void* floresta_ultrafast_create() noexcept {
    try {
        return new Context();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void floresta_ultrafast_destroy(void* context) noexcept {
    delete static_cast<Context*>(context);
}

// Returns zero when every output is defined, irrespective of signature validity.
// Native exceptions are infrastructure errors, never an invalid-signature result.
extern "C" int floresta_ultrafast_verify(void* opaque, const Check* checks,
                                       std::size_t count, std::uint8_t* results) noexcept {
    if (opaque == nullptr || count > max_batch ||
        (count != 0 && (checks == nullptr || results == nullptr))) return 1;
    try {
        auto& context = *static_cast<Context*>(opaque);
        context.ecdsa.clear();
        context.schnorr.clear();
        context.ecdsa_positions.clear();
        context.schnorr_positions.clear();
        std::fill_n(results, count, std::uint8_t{0});
        for (std::size_t i = 0; i < count; ++i) {
            const auto& check = checks[i];
            if (check.kind == 0) {
                secp256k1::ECDSABatchEntry entry{};
                if (!secp256k1::ECDSASignature::parse_compact_strict(check.signature, entry.signature) ||
                    !parse_point(check.public_key, entry.public_key)) continue;
                // High-S is valid Bitcoin consensus ECDSA. The interpreter owns
                // LOW_S policy; normalize only after rejecting noncanonical r/s.
                if (!entry.signature.is_low_s()) entry.signature.s = entry.signature.s.negate_var();
                std::memcpy(entry.msg_hash.data(), check.message, 32);
                context.ecdsa.push_back(entry);
                context.ecdsa_positions.push_back(i);
            } else if (check.kind == 1) {
                secp256k1::SchnorrBatchEntry entry{};
                if (!secp256k1::SchnorrSignature::parse_strict(check.signature, entry.signature)) continue;
                std::memcpy(entry.pubkey_x.data(), check.public_key, 32);
                std::memcpy(entry.message.data(), check.message, 32);
                context.schnorr.push_back(entry);
                context.schnorr_positions.push_back(i);
            } else {
                return 1;
            }
        }

        if (!context.ecdsa.empty()) {
            const bool valid = secp256k1::ecdsa_batch_verify(context.ecdsa);
            for (auto position : context.ecdsa_positions) results[position] = 1;
            if (!valid) {
                context.invalid.clear();
                secp256k1::ecdsa_batch_identify_invalid(context.ecdsa.data(), context.ecdsa.size(), context.invalid);
                for (auto index : context.invalid) results[context.ecdsa_positions[index]] = 0;
            }
        }
        if (!context.schnorr.empty()) {
            const bool valid = secp256k1::schnorr_batch_verify(context.schnorr);
            for (auto position : context.schnorr_positions) results[position] = 1;
            if (!valid || context.schnorr.size() > schnorr_individual_cutoff) {
                // Invalid CHECKMULTISIG candidates are normal. Return individual
                // verdicts, not a false blanket verdict for an invalid batch.
                // Confirm even successful MSM batches: consensus cannot rely on
                // a randomized equation with a nonzero false-accept probability.
                context.invalid.clear();
                secp256k1::schnorr_batch_identify_invalid(context.schnorr.data(), context.schnorr.size(), context.invalid);
                for (auto index : context.invalid) results[context.schnorr_positions[index]] = 0;
            }
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
