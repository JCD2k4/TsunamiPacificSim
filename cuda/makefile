# Name for the profiler reports, change it with: make profile REPORT=something
REPORT := $(shell date +%m-%d_%H-%M-%S)
PROFILE_DIR := build/profile
REPORT_DIR := profiles

tsunami: main.cu
	nvcc -O3 -arch=native -o tsunami main.cu

run: tsunami
	./tsunami

# Makes overview_REPORT.nsys-rep (real kernel times) and kernels_REPORT.ncu-repz (kernel details)
# Saved in the profiles folder. Works on copies of main.cu, so main.cu itself never changes
profile:
	@if pgrep tsunami; then echo "tsunami is already running (process above), stop it first"; exit 1; fi
	@if [ -e $(REPORT_DIR)/overview_$(REPORT).nsys-rep ] || [ -e $(REPORT_DIR)/kernels_$(REPORT).ncu-repz ]; then echo "Reports named $(REPORT) already exist, pick another name"; exit 1; fi
	@mkdir -p $(PROFILE_DIR) $(REPORT_DIR)
	@sed -e 's/SIMULATED_SECONDS{[^}]*}/SIMULATED_SECONDS{300.0f}/' -e 's/pacific_[0-9]*min/pacific_1min/' main.cu > $(PROFILE_DIR)/1min.cu
	@sed -e 's/pacific_1min/pacific_4min/' $(PROFILE_DIR)/1min.cu > $(PROFILE_DIR)/4min.cu
	@grep -q 'SIMULATED_SECONDS{300.0f}' $(PROFILE_DIR)/1min.cu && grep -q 'pacific_4min' $(PROFILE_DIR)/4min.cu || { echo "Could not find SIMULATED_SECONDS{ or pacific_ in main.cu"; exit 1; }
	nvcc -O3 -arch=native -lineinfo -o $(PROFILE_DIR)/tsunami_1min $(PROFILE_DIR)/1min.cu
	nvcc -O3 -arch=native -lineinfo -o $(PROFILE_DIR)/tsunami_4min $(PROFILE_DIR)/4min.cu
	nsys profile -o $(REPORT_DIR)/overview_$(REPORT) $(PROFILE_DIR)/tsunami_1min
	ncu -c 4 --kill yes --set full --import-source yes -o $(REPORT_DIR)/kernels_$(REPORT) $(PROFILE_DIR)/tsunami_4min
	@echo "Saved $(REPORT_DIR)/overview_$(REPORT).nsys-rep and $(REPORT_DIR)/kernels_$(REPORT).ncu-repz"

clean:
	rm -f tsunami
	rm -rf $(PROFILE_DIR)

.PHONY: run profile clean
