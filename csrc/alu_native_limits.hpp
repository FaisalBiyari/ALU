// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace alu_native {
inline bool positive_dim(int64_t n) { return n > 0 && n <= INT_MAX / 4; }
inline bool split_ok(int64_t k, int64_t p) {
    return k > 0 && p > 0 && p <= 65535 && k % p == 0 && (k / p) % 8 == 0;
}
inline bool skinny_split_ok(int64_t k, int64_t p) {
    return (p == 1 || p == 2 || p == 4) && split_ok(k, p);
}
inline int env_int(const char* name, int fallback, int lo, int hi) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return fallback;
    char* end = nullptr;
    errno = 0;
    long value = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0' || value < lo || value > hi)
        throw std::invalid_argument(std::string(name) + ": invalid integer or out of range");
    return static_cast<int>(value);
}
}
