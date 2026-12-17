# SPDX-License-Identifier: Apache-2.0
CLANG ?= clang
CC ?= gcc
ARCH := $(shell uname -m)

BPF_CFLAGS := -O2 -g -target bpf -idirafter /usr/include/$(ARCH)-linux-gnu -Wall -Werror
HOST_CFLAGS := -O2 -Wall -Werror -Wextra -std=gnu11

LLVM_OBJDUMP := $(shell command -v llvm-objdump 2>/dev/null || command -v llvm-objdump-19 2>/dev/null || command -v llvm-objdump-18 2>/dev/null || command -v llvm-objdump-16 2>/dev/null)

BPF_OBJS := reo_xdp.bpf.o reo_tc_egress.bpf.o
TEST_BIN := test_sketch_math

.PHONY: all test check-stack clean

all: $(BPF_OBJS) $(TEST_BIN)

reo_xdp.bpf.o: reo_xdp.bpf.c reo_bpf_core.h bpf_compat.h reo_common.h reo_sketch_math.h
	$(CLANG) $(BPF_CFLAGS) -c $< -o $@

reo_tc_egress.bpf.o: reo_tc_egress.bpf.c reo_bpf_core.h bpf_compat.h reo_common.h reo_sketch_math.h
	$(CLANG) $(BPF_CFLAGS) -c $< -o $@

$(TEST_BIN): test_sketch_math.c reo_common.h reo_sketch_math.h
	$(CC) $(HOST_CFLAGS) $< -o $@ -lm

test: $(TEST_BIN)
	./$(TEST_BIN)

check-stack: $(BPF_OBJS)
	@if [ -z "$(LLVM_OBJDUMP)" ]; then \
		echo "llvm-objdump not found; skipping stack inspection"; \
		exit 0; \
	fi
	@for obj in $(BPF_OBJS); do \
		echo "=== Stack & section check: $$obj ==="; \
		max_off=0; \
		for hex in $$($(LLVM_OBJDUMP) -d $$obj | grep -oE 'r10 - 0x[0-9a-fA-F]+' | sed 's/.*0x/0x/'); do \
			val=$$(printf '%d' "$$hex"); \
			if [ "$$val" -gt "$$max_off" ]; then max_off=$$val; fi; \
		done; \
		echo "$$obj max stack offset: $$max_off bytes (limit: 512)"; \
		if [ "$$max_off" -ge 512 ]; then \
			echo "ERROR: $$obj stack usage $$max_off >= 512 bytes"; \
			exit 1; \
		fi; \
	done

clean:
	rm -f $(BPF_OBJS) $(TEST_BIN)
