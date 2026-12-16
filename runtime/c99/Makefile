CC ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Werror

all: principia_cli

principia_cli: principia_rt.c principia_cli.c principia_rt.h
	$(CC) $(CFLAGS) principia_rt.c principia_cli.c -lm -o principia_cli

clean:
	rm -f principia_cli principia_cli.exe *.o
