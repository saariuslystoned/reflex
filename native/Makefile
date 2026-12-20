CXX ?= clang++
CC ?= clang
CXXFLAGS ?= -std=c++17 -O3 -pthread -Inative

.PHONY: all parity clean

all: parity

parity: reflex_v2_parity_cli

reflex_v2_parity_cli: reflex_v2_parity_cli.cpp reflex_decision_scorer.cpp reflex_decision_scorer.h
	$(CXX) -std=c++17 -O3 -pthread -I. reflex_v2_parity_cli.cpp reflex_decision_scorer.cpp -o reflex_v2_parity_cli

clean:
	rm -f reflex_v2_parity_cli *.o
