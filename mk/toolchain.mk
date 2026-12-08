# Compiler and numerical policy. Every library object is built with these.
# Never assign LIB, INCLUDE, LINK or CL: they are MSVC environment variables.

CC ?= cc
# Native MSVC or clang-cl (Windows; source tools/msvc-env.sh first).
AXL_MSVC := $(filter cl cl.exe clang-cl clang-cl.exe,$(notdir $(CC)))

ifeq ($(AXL_MSVC),)
CFLAGS ?= -O3 -g
WARN = -std=c11 -Wall -Wextra -pedantic -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes
# Evaluate floating-point expressions as written: no implicit FMA contraction.
# The scalar reference kernels (src/engine/kernels.h) define canonical bits
# that SIMD tiers reproduce; contraction would change them.
FPFLAGS = -ffp-contract=off
LDLIBS = -lm -lpthread
CXX ?= c++
AR ?= ar
# Output and link conventions of the GCC-style drivers.
obj_out = -o $(1)
exe_out = -o $(1)
exe_prep =
archive = rm -f $(1) && $(AR) rcs $(1) $(2)
CONSUMER_C = $(CC) -std=c11 -Wall -Wextra -pedantic -Werror
CONSUMER_CXX = $(CXX) -x c++ -std=c++11 -Wall -Wextra -pedantic -Werror
cxx_source = $(1)

# Target platform, from the compiler (cross-builds included): linux, darwin, windows.
AXL_TARGET := $(shell $(CC) -dumpmachine 2>/dev/null)
# GCC reports x86_64-w64-mingw32, clang x86_64-w64-windows-gnu.
ifneq (,$(findstring mingw,$(AXL_TARGET))$(findstring windows,$(AXL_TARGET)))
AXL_OS = windows
LDLIBS = -lm
else ifneq (,$(findstring darwin,$(AXL_TARGET)))
AXL_OS = darwin
else
AXL_OS = linux
endif
else
# MSVC (cl) or clang-cl, x64 or ARM64. C11 with the C library of the Universal CRT.
AXL_OS = windows
AXL_TOOLCHAIN := $(if $(filter clang-cl%,$(AXL_MSVC)),clang-cl,msvc)
ifeq ($(origin CFLAGS),undefined)
CFLAGS = /O2 /Z7
endif
WARN = /nologo /utf-8 /std:c11 /W4 /WX /MD
ifeq ($(AXL_TOOLCHAIN),msvc)
WARN += /experimental:c11atomics
# /fp:precise does not contract a*b+c into FMA (contraction needs /fp:contract).
FPFLAGS = /fp:precise
else
# clang-cl: precise is the default model; only contraction needs turning off.
FPFLAGS = /clang:-ffp-contract=off
endif
CPPFLAGS += -D_CRT_SECURE_NO_WARNINGS
LDLIBS =
LDFLAGS = /DYNAMICBASE /NXCOMPAT
obj_out = /Fo$(1)
# A program's objects go to a directory of its own (clang-cl refuses /Fo with
# a file name once a library is also on the command line), so parallel links
# never share one; exe_prep creates it.
exe_out = /Fe$(1) /Fo$(1).objects/
exe_prep = mkdir -p $(1).objects &&
archive = lib.exe /nologo /OUT:$(1) $(2)
CONSUMER_C = $(CC) /nologo /utf-8 /std:c11 /W4 /WX /MD
# /Tp marks only the source as C++ (/TP would also apply to the libraries).
CONSUMER_CXX = $(CC) /nologo /utf-8 /std:c++14 /W4 /WX /EHsc /MD
cxx_source = /Tp$(1)
CUDA_HOST_FLAGS = -Xcompiler=/MD
endif

# Library objects are position-independent with hidden visibility: only AXL_API
# symbols are exported from the shared library. The static archive is built from
# the same objects.
ifneq ($(AXL_OS),windows)
LIB_CFLAGS = -fPIC -fvisibility=hidden
endif

# Linking a program: GCC-style drivers take libraries after the sources; cl and
# clang-cl pass linker options after /link.
ifeq ($(AXL_MSVC),)
link_tail = $(PROGRAM_LDFLAGS) $(LDFLAGS) $(1) $(LDLIBS)
else
link_tail = $(1) /link $(LDFLAGS)
endif

# Hardening (HARDEN=0 disables). Kept out of CFLAGS so a CFLAGS override (for
# example the sanitizer targets) does not drop it silently. None of these flags
# changes floating-point code generation.
HARDEN ?= 1
ifeq ($(HARDEN),1)
ifneq ($(AXL_MSVC),)
HARDEN_CFLAGS = /GS /guard:cf
LDFLAGS += /guard:cf
else ifneq ($(AXL_OS),windows)
HARDEN_CFLAGS = -fstack-protector-strong
endif
ifeq ($(AXL_OS),linux)
HARDEN_CPPFLAGS = -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3
PROGRAM_CFLAGS = -fPIE
PROGRAM_LDFLAGS = -pie
LDFLAGS += -Wl,-z,relro,-z,now,-z,noexecstack
endif
endif
