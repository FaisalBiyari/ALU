// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include <cstdlib>
#include <cstring>

namespace alu {
inline bool env_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

inline bool env_word_equals(const char* first, const char* last, const char* word) {
    while (first != last && *word) {
        char c = *first++;
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
        if (c != *word++) return false;
    }
    return first == last && *word == '\0';
}

// ASCII whitespace/case; no allocation on the native dispatch path.
// Defaults apply only when unset; explicit empty/0/false/no/off are false.
inline bool env_flag(const char* name, bool fallback = false) {
    const char* first = std::getenv(name);
    if (!first) return fallback;
    const char* last = first + std::strlen(first);
    while (first != last && env_space(*first)) ++first;
    while (last != first && env_space(last[-1])) --last;
    return first != last &&
           !env_word_equals(first, last, "0") &&
           !env_word_equals(first, last, "false") &&
           !env_word_equals(first, last, "no") &&
           !env_word_equals(first, last, "off");
}
} // namespace alu
