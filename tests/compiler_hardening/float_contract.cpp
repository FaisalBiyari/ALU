#include "float_contract_cases.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>

struct LanguageProbe { bool bit : 1 = false; };  // Valid C++20, no extension required.

int main() {
    volatile std::array<float, 5> unused{}; (void)unused;
    volatile float pi = std::numeric_limits<float>::infinity();
    volatile float ni = -std::numeric_limits<float>::infinity();
    volatile float nan = std::numeric_limits<float>::quiet_NaN();
    volatile float pz = 0.0f, nz = -0.0f;
    const unsigned int mask = alu_float_contract(pi, ni, nan, pz, nz);
    LanguageProbe p;
    if (p.bit || mask != ALU_FLOAT_CONTRACT_ALL) {
        std::fprintf(stderr, "ALU_HOST_FLOAT_CONTRACT_FAIL mask=0x%x expected=0x%x\n",
                     mask, ALU_FLOAT_CONTRACT_ALL);
        return 1;
    }
    std::printf("ALU_HOST_FLOAT_CONTRACT_PASS checks=12 mask=0x%x\n", mask);
    return 0;
}
