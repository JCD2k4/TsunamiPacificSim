# Compares the three versions of the simulator
#   make bench              full 3 hour simulation, 3 rounds (about 25 minutes)
#   make bench RUNS=1       one round
#   make quick              5 simulated minutes, 3 rounds (about 1 minute)
# Results are saved in the results folder. Plug the laptop in and close anything else using the GPU
VERSIONS := 1_original 2_floats 3_cosine_tables
RUNS := 3
SIM_SECONDS := 10800
CSV := results/$(shell date +%m-%d_%H-%M-%S)_$(SIM_SECONDS)s.csv

all: $(VERSIONS:%=build/%)

build/%: %.cu
	@mkdir -p build
	nvcc -O3 -arch=native -o $@ $<

# Each round runs every version once, so heat and power limits affect them all equally
bench: all
	@mkdir -p results
	@nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader
	@echo "version,simulated_s,steps,load_s,setup_s,loop_s,total_s,calculation_ms,momentum_ms,billion_cells_per_s,wave_min_m,wave_max_m" > $(CSV)
	@for run in $$(seq $(RUNS)); do for v in $(VERSIONS); do \
		echo; echo "===== Round $$run of $(RUNS): $$v"; \
		./build/$$v $(SIM_SECONDS) $(CSV) || exit 1; done; done
	@echo; $(MAKE) -s summary CSV=$(CSV)

quick:
	@$(MAKE) -s bench SIM_SECONDS=300

# Show the median of every round again: make summary CSV=results/file.csv
summary:
	@awk -F, -f summary.awk $(CSV)
	@echo "Saved $(CSV)"

clean:
	rm -rf build

.PHONY: all bench quick summary clean
