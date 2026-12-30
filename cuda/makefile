tsunami: main.cu
	nvcc -O3 -arch=native -o tsunami main.cu

run: tsunami
	./tsunami

clean:
	rm -f tsunami

.PHONY: run clean
