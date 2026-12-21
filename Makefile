CC ?= gcc
CFLAGS ?= -O3 -march=native
SIMS = dqm2 dqasync dqgt dqm_m2t dqm_m2r dq3 dqmk m2basins dqaut autbasins dqdiag dqasyncdiag
all: $(addprefix bin/,$(SIMS))
bin/%: src/%.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $< -lm
clean:
	rm -f $(addprefix bin/,$(SIMS))
.PHONY: all clean
