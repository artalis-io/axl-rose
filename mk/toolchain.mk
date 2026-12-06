# Compiler and numerical policy. Every library object is built with these.

CC ?= cc
CFLAGS ?= -O3 -g
WARN = -std=c11 -Wall -Wextra -pedantic -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes
# Evaluate floating-point expressions as written: no implicit FMA contraction.
# The scalar reference kernels (src/engine/kernels.h) define canonical bits
# that SIMD tiers reproduce; contraction would change them.
FPFLAGS = -ffp-contract=off
LDLIBS = -lm -lpthread
