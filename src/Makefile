# Copyright (C) 2026 Simone Riva
#
# This file is part of Faddeeva-Function.
#
# This library is free software; you can redistribute it and/or modify it under
# the terms of the GNU Lesser General Public License version 2.1, as published
# by the Free Software Foundation.
#
# This library is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with this library; if not, see <https://www.gnu.org/licenses/>.
#
# SPDX-License-Identifier: LGPL-2.1-only

# Faddeeva w(z): builds the library and the programs in build/. Nothing is run.
# The MIT Faddeeva sources (for compare and bench_rand) are downloaded into build/mit/.
#   make          build everything
#   make clean    remove build/
# Variables: CXX CC ARCH VEC OPT BUILD, e.g. make CXX=icpx CC=icx

ARCH  ?= -march=native
OPT   ?= -O3 -ffast-math
VEC   ?= $(if $(findstring x86_64,$(shell $(CXX) -dumpmachine)),-mprefer-vector-width=512)
BUILD ?= build

FLAGS    := $(OPT) $(ARCH) $(VEC) -Wall -Wextra -Ic99
CFLAGS   += $(FLAGS) -std=c99 -pedantic -ffp-contract=fast
CXXFLAGS += $(FLAGS) -std=c++17 -Icpp -Itests -I$(BUILD)/mit

HDRS     := $(wildcard c99/*.h cpp/*.h tests/*.hpp)
OBJ      := $(BUILD)/fad_fixed_y.o $(BUILD)/fad_any_z.o
LIB      := $(BUILD)/libfaddeeva_c99.so
C_APPS   := $(addprefix $(BUILD)/,example_c99 acc_c99 special_c99 bench_c99)
MIT_APPS := $(addprefix $(BUILD)/,compare bench_rand)
CXX_APPS := $(addprefix $(BUILD)/,example_cpp test bench) $(MIT_APPS)

MIT_URL := http://ab-initio.mit.edu
MIT_SRC := $(BUILD)/mit/Faddeeva.cc $(BUILD)/mit/Faddeeva.hh
SHA256_Faddeeva.cc := 46dc0d4e7d81ddcce5a95953b97d31696ffb424228e751aac10dfd9aeb3430a0
SHA256_Faddeeva.hh := c21f02ba67af33f56eb89eba23286f0c01af3c9a3142b7664fa5303874e6316a

.PHONY: all clean
all: $(LIB) $(C_APPS) $(CXX_APPS)

$(OBJ): $(BUILD)/%.o: c99/%.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB): c99/fad_fixed_y.c c99/fad_any_z.c $(HDRS) | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -shared $(filter %.c,$^) -o $@ -lm

$(MIT_SRC): $(BUILD)/mit/%:
	mkdir -p $(@D)
	curl -fsSL $(MIT_URL)/$* -o $@.tmp
	echo "$(SHA256_$*)  $@.tmp" | sha256sum -c -
	mv $@.tmp $@

$(BUILD)/Faddeeva.o: $(MIT_SRC)
	$(CXX) $(OPT) $(ARCH) -std=c++17 -w -c $< -o $@

$(C_APPS): $(BUILD)/%: tests/%.c $(OBJ) $(HDRS)
	$(CC) $(CFLAGS) $(filter %.c %.o,$^) -o $@ -lm

$(MIT_APPS): $(BUILD)/Faddeeva.o $(MIT_SRC)
$(CXX_APPS): $(BUILD)/%: tests/%.cpp $(OBJ) $(HDRS)
	$(CXX) $(CXXFLAGS) $(filter %.cpp %.o,$^) -o $@ -lm

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
