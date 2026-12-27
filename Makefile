CFLAGS ?= -march=native

dictation-clean: src/dictation-clean.c src/numbers.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -Wall -Wextra -O3 -ffast-math -fopenmp $(LDFLAGS) -o $@ $^ -lm -lpcre2-8

test: dictation-clean
	./test.sh $(CLEANUP)

.PHONY: test
