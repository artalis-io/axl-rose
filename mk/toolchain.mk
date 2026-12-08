# Compiler and numerical policy. Every library object is built with these.

CC ?= cc
CFLAGS ?= -O3 -g
WARN = -std=c11 -Wall -Wextra -pedantic -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes
# Evaluate floating-point expressions as written: no implicit FMA contraction.
# The scalar reference kernels (src/engine/kernels.h) define canonical bits
# that SIMD tiers reproduce; contraction would change them.
FPFLAGS = -ffp-contract=off
LDLIBS = -lm -lpthread
CXX ?= c++
AR ?= ar

# Target platform, from the compiler (cross-builds included): linux, darwin, windows.
AXL_TARGET := $(shell $(CC) -dumpmachine 2>/dev/null)
# GCC reports x86_64-w64-mingw32, clang x86_64-w64-windows-gnu.
ifneq (,$(findstring mingw,$(AXL_TARGET))$(findstring windows,$(AXL_TARGET)))
AXL_OS = windows
else ifneq (,$(findstring darwin,$(AXL_TARGET)))
AXL_OS = darwin
else
AXL_OS = linux
endif

# Library objects are position-independent with hidden visibility: only AXL_API
# symbols are exported from the shared library. The static archive is built from
# the same objects.
ifneq ($(AXL_OS),windows)
LIB_CFLAGS = -fPIC -fvisibility=hidden
endif

# Hardening (HARDEN=0 disables). Kept out of CFLAGS so a CFLAGS override (for
# example the sanitizer targets) does not drop it silently. None of these flags
# changes floating-point code generation.
HARDEN ?= 1
ifeq ($(HARDEN),1)
ifneq ($(AXL_OS),windows)
HARDEN_CFLAGS = -fstack-protector-strong
endif
ifeq ($(AXL_OS),linux)
HARDEN_CPPFLAGS = -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3
PROGRAM_CFLAGS = -fPIE
PROGRAM_LDFLAGS = -pie
LDFLAGS += -Wl,-z,relro,-z,now,-z,noexecstack
endif
endif
