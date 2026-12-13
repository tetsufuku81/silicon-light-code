CC     ?= gcc
CFLAGS ?= -O2 -Wall -Wextra

dsp: dsp.c
	$(CC) $(CFLAGS) -o dsp dsp.c -lm

.PHONY: verify bench clean
verify: dsp
	python3 verify_c.py

bench: dsp
	./dsp bench 1000000 7

clean:
	rm -f dsp
