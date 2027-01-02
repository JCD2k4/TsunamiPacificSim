//BENCHMARK COPY OF main.cu
//COSINE TABLES: floats, plus precomputed cosines in constant memory
//The kernels are unchanged. Only main() has timing code added

#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <chrono>


constexpr float g{9.81f}; //Gravity
constexpr float CELL_DIFF{1850.0f}; // THe difference in meters between the 2 cell centers
constexpr float EARTH_RADIUS{6'371'000.0}; //Meters
constexpr float CFL_SAFETY{0.8}; //Use 80% of the largest stable time step
constexpr float SIMULATED_SECONDS{10'800.0f}; //How much time after the earthquake to simulate
constexpr float BUOY_SAMPLE_SECONDS{30.0f}; //About how often to record eta at the buoys
constexpr float SHAKING_SECONDS{1200.0f}; //Skip buoy readings before this, the earthquake itself shakes the sensors
constexpr unsigned long GRID_ROW_COUNT{7'200}; //size should be 7200
//Picks the time step in seconds. Runs once on the CPU, before the time loop
//dt <= 1 / (sqrt(g * h) * sqrt(1/dx^2 + 1/dy^2)), checked for every cell
//south and spacing are in degrees, straight from the file header

//Precomputes the cosf of different lat calcs due to a lot of redundant calcs. South edge is redundant (row south = row - 1 north)
//Thanks NSIGHT!!!
__constant__ float latitudePreCalc[GRID_ROW_COUNT];
__constant__ float latitudeNorthPreCalc[GRID_ROW_COUNT];

float CalculateCFLCondition(const std::vector<float>& depth, int nx, int ny, double south, double spacing){

    //Because dt isn't infinitely thin, we must use a CFL condition. 
    //The CFL condition ensures that every cell in our depth and eta arrays gets visited
    //Without it, cells could be skipped and give us a completely wrong simulation

    const double degToRad{std::acos(-1.0) / 180.0};
    const double dy{EARTH_RADIUS * spacing * degToRad}; //Same for every row
    double smallestDt{std::numeric_limits<double>::infinity()};

    for (int row = 0; row < ny; ++row){
        //dx only depends on latitude, so the deepest cell in a row has that row's smallest dt
        auto rowStart{depth.begin() + static_cast<size_t>(row) * nx};
        double deepest{*std::max_element(rowStart, rowStart + nx)};
        if (deepest <= 0) continue; //Row is all land

        double latitude{(south + (row + 0.5) * spacing) * degToRad}; //Center of the row
        double dx{dy * std::cos(latitude)}; //Cells get narrower toward the poles

        double waveSpeed{std::sqrt(g * deepest)};
        double dt{1.0 / (waveSpeed * std::sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy)))};
        smallestDt = std::min(smallestDt, dt);
    }

    return static_cast<float>(CFL_SAFETY * smallestDt);
}


//Finds which grid cell each buoy is in, in the same order as the buoy file
//west, south and spacing are in degrees, straight from the grid file header
std::vector<size_t> FindBuoyCells(const std::string& path, int nx, int ny, double west, double south, double spacing){

    std::vector<size_t> buoyCells;

    std::ifstream file(path);
    if (!file){
        std::cerr << "Could Not Find Buoy File\n";
        return buoyCells;
    }

    int stationNumber, count;
    double lat, lon;
    while (file >> stationNumber >> lat >> lon >> count){
        int col{static_cast<int>(std::floor((lon - west) / spacing))};
        int row{static_cast<int>(std::floor((lat - south) / spacing))};
        if (col < 0 || col >= nx || row < 0 || row >= ny){
            std::cerr << "Buoy " << stationNumber << " is outside the grid\n";
            return {};
        }
        buoyCells.push_back(static_cast<size_t>(row) * nx + col);

        //Skip this buoy's readings to get to the next buoy
        float seconds, height;
        for (int i = 0; i < count; ++i) file >> seconds >> height;
    }

    return buoyCells;
}

//Returns the maximum difference in meters between simulated eta and the buoy text file in path, or -1 if it fails
//simulated[buoy][sample] is eta at that buoy, sample 0 is the starting wave and they are sampleSeconds apart
float BuoysComparisonFunction(const std::vector<std::vector<float>>& simulated, float sampleSeconds, const std::string& path){

    //Load File
    std::ifstream file(path);
    if (!file){
        std::cerr << "Could Not Find Buoy File\n";
        return -1;
    }

    //file params (first line of each buoy)
    int stationNumber, count;
    float lat, lon;
    float maxDifference{-1}; //Stays -1 if there was nothing to compare

    //Iterate through BUOYS FILE
    for (size_t buoy = 0; buoy < simulated.size() && file >> stationNumber >> lat >> lon >> count; ++buoy){
        const std::vector<float>& wave{simulated[buoy]};

        int compared{0};
        float buoyDifference{0};
        float simulatedPeak{0}, simulatedPeakTime{0};
        float recordedPeak{0}, recordedPeakTime{0};

        for (int i = 0; i < count; ++i){
            float seconds, height;
            file >> seconds >> height;
            if (seconds < SHAKING_SECONDS) continue;

            //The reading falls between two samples, so draw a straight line between them
            size_t sample{static_cast<size_t>(seconds / sampleSeconds)};
            if (sample + 1 >= wave.size()) continue; //Past the end of the simulation
            float fraction{seconds / sampleSeconds - sample};
            float simulatedHeight{wave[sample] + fraction * (wave[sample + 1] - wave[sample])};

            buoyDifference = std::max(buoyDifference, std::abs(simulatedHeight - height));
            if (simulatedHeight > simulatedPeak){
                simulatedPeak = simulatedHeight;
                simulatedPeakTime = seconds;
            }
            if (height > recordedPeak){
                recordedPeak = height;
                recordedPeakTime = seconds;
            }
            ++compared;
        }

        if (compared == 0){
            std::cout << "Buoy " << stationNumber << ": no readings to compare\n";
            continue;
        }
        std::cout << "Buoy " << stationNumber << ": max difference " << buoyDifference
                  << " m, simulated peak " << simulatedPeak << " m at " << simulatedPeakTime
                  << " s, recorded peak " << recordedPeak << " m at " << recordedPeakTime << " s\n";
        maxDifference = std::max(maxDifference, buoyDifference);
    }

    return maxDifference;
}

//Equations we need to solve:
// d(eta)/dt + dM/dx + dN/dy = 0 (the derivatives are partial derivatives)
// dM/dt + g * h * d(eta)/dx = 0
// dN/dt + g * h * d(eta)/dy = 0

// d(eta)/dt = how fast the surface is rising at a given spot
// dM/dx = eastward flow leaving - eastward flow entering per meter
// dN/dy = northward flow leaving - northward flow entering per meter

//We define eta as the sea surface height above its normal level (neg value means below)

//As of the week of 12/27, this will be super simple and not take
//Earth curvature and rotation as well as water dispersion is left out

//I define east and north as the respective positive directions for x and y
//Row 0 is the south edge
//Col 0 is the west edge

//eta and depth sit at the center of each cell
//M[row * nx + col] is the flow through that cell's east face, N is the flow through its north face

//Pass 1: update eta from the flow in and out of each cell
__global__
void WaveCalculationKernel(float* eta, const float* M, const float* N, int nx, int ny, float dt, float south, float spacing){

    unsigned int col{blockDim.x * blockIdx.x + threadIdx.x}; //might have to adjust for longitude
    unsigned int row{blockDim.y * blockIdx.y + threadIdx.y}; //might have to adjust for latitude

    if (col < nx && row < ny){

        //A cell's west face is its west neighbor's east face, same idea for south
        //Nothing flows in through the west and south edges of the map
        float M_east{M[row * nx + col]};
        float M_west{0.0f};
        float N_north{N[row * nx + col]};
        float N_south{0.0f};

        //boundary conditions
        if (col > 0) M_west = M[row * nx + col - 1];
        if (row > 0) N_south = N[(row - 1) * nx + col];


        //eta equation for a round earth instead of the previous commit's flat earth
        const float degToRad{acosf(-1.0f) / 180.0f};
        const float dLat{spacing * degToRad}; //change in latitude
        const float dLong{dLat}; //change in longitude

        //Conservation of water is given by eta
        eta[row * nx + col] -= dt / (EARTH_RADIUS * latitudePreCalc[row]) * (((M_east - M_west) / dLong) - ((N_south * latitudeNorthPreCalc[row > 0 ? row - 1 : 0] - N_north * latitudeNorthPreCalc[row]) / dLat));
    }

}

//Pass 2: update M and N from the new eta on either side of each face
//Has to run after pass 1 has finished for the whole grid
__global__
void WaveMomentumKernel(const float* depth, const float* eta, float* M, float* N, int nx, int ny, float dt, float south, float spacing){

    unsigned int col{blockDim.x * blockIdx.x + threadIdx.x};
    unsigned int row{blockDim.y * blockIdx.y + threadIdx.y};

    if (col < nx && row < ny){


        float h_center{depth[row * nx + col]};
        float eta_center{eta[row * nx + col]};


        //Calculate the latitutde, as well as the change in latitude and change in longitude
        //Optimization note: I don't believe the grid's granularity justifies using doubles
        //Performance is piss poor due to not abusing the RTX 5070 FP32 hardware

        const float degToRad{acosf(-1.0f) / 180.0f};
        float latitude{(south + (row + 0.5f) * spacing) * degToRad};
        const float dLat{spacing * degToRad}; //change in latitude
        const float dLong{dLat}; //change in longitude

        //M and N start at 0 and are only changed on faces with water on both sides
        //So coastlines and the edges of the map act like walls and reflect the wave
        if (col < nx - 1){
            float h_east{depth[row * nx + col + 1]};
            if (h_center > 0 && h_east > 0){
                float east_face{(h_center + h_east) / 2};
                M[row * nx + col] -= dt * g * east_face * (eta[row * nx + col + 1] - eta_center) / (EARTH_RADIUS * (cos(latitude)) * dLong);
            }
        }

        if (row < ny - 1){
            float h_north{depth[(row + 1) * nx + col]};
            if (h_center > 0 && h_north > 0){
                float north_face{(h_center + h_north) / 2};
                N[row * nx + col] -= dt * g * north_face *  (eta[(row + 1) * nx + col] - eta_center) / (EARTH_RADIUS * dLat);
            }
        }

    }

}


//BENCHMARK CODE
//std::chrono times whole sections on the CPU. CUDA events time each kernel on the GPU itself
using Clock = std::chrono::steady_clock;
constexpr int EVENT_SAMPLE_STEPS{10}; //Time the kernels on every 10th step, so the timing barely affects the run

double SecondsBetween(Clock::time_point start, Clock::time_point end){
    return std::chrono::duration<double>(end - start).count();
}

//Events recorded before, between and after the two kernels of one step
struct StepEvents{
    cudaEvent_t start, middle, end;
};

double Median(std::vector<float> times){
    if (times.empty()) return 0;
    std::sort(times.begin(), times.end());
    const size_t half{times.size() / 2};
    return times.size() % 2 ? times[half] : (times[half - 1] + times[half]) / 2.0;
}

//Usage: ./program [simulated seconds] [csv file to add the results to]
int main(int argc, char* argv[]){

    const auto programStart{Clock::now()};
    const float simulatedSeconds{argc > 1 ? std::stof(argv[1]) : SIMULATED_SECONDS};


    //Open Pacific 1 Minute in Binary mode
    std::ifstream file("../../data/pacific_1min.bin", std::ios::binary);
    if (!file){
        std::cerr << "Could Not Find File\n";
        return 1;
    }

    //Header
    int size[2];      //nx, ny (long and lat)
    double origin[3]; //west, south, spacing (degrees)
    file.read(reinterpret_cast<char*>(size), sizeof(size));
    file.read(reinterpret_cast<char*>(origin), sizeof(origin));

    //Grids
    const size_t cells{static_cast<size_t>(size[0]) * size[1]};
    const size_t bytes{cells * sizeof(float)};
    std::vector<float> depth(cells); //Water depth in meters, 0 on land
    std::vector<float> eta(cells);   //Starting wave height in meters
    file.read(reinterpret_cast<char*>(depth.data()), bytes);
    file.read(reinterpret_cast<char*>(eta.data()), bytes);
    if (!file){
        std::cerr << "Could Not Read File\n";
        return 1;
    }
    std::cout << "Loaded " << size[0] << " x " << size[1] << " cells\n";
    const auto loadEnd{Clock::now()};

    //Copy to the GPU
    float* depth_d{nullptr};
    float* eta_d{nullptr};

    //Flow grids, these keep their values between time steps
    float* M_d{nullptr}; //Eastward flow through each cell's east face
    float* N_d{nullptr}; //Northward flow through each cell's north face

    if (cudaMalloc(&depth_d, bytes) != cudaSuccess ||
        cudaMalloc(&eta_d, bytes) != cudaSuccess || 
        cudaMalloc(&M_d, bytes) != cudaSuccess || 
        cudaMalloc(&N_d, bytes) != cudaSuccess ){
        std::cerr << "Not Enough GPU Memory\n";
        return 1;
    }

    cudaMemcpy(depth_d, depth.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(eta_d, eta.data(), bytes, cudaMemcpyHostToDevice);

    //The water starts out still
    cudaMemset(M_d, 0, bytes);
    cudaMemset(N_d, 0, bytes);

    int nx{size[0]};
    int ny{size[1]};
    const float dt{CalculateCFLCondition(depth, nx, ny, origin[1], origin[2])};
    std::cout << "Time step: " << dt << " s\n";
    dim3 blockSize(16, 16);
    dim3 gridSize((nx + blockSize.x - 1) / blockSize.x,
                  (ny + blockSize.y - 1) / blockSize.y);
    
    //Record eta at each buoy as the simulation runs, starting with the starting wave
    const std::string buoyPath{"../../data/buoys.txt"};
    const std::vector<size_t> buoyCells{FindBuoyCells(buoyPath, nx, ny, origin[0], origin[1], origin[2])};
    if (buoyCells.empty()) return 1;
    std::vector<std::vector<float>> simulated(buoyCells.size());
    for (size_t buoy = 0; buoy < buoyCells.size(); ++buoy) simulated[buoy].push_back(eta[buoyCells[buoy]]);
    const int stepsPerSample{std::max(1, static_cast<int>(BUOY_SAMPLE_SECONDS / dt))};

    //Precompute cosines of lat and lat north (TO DO)
    const float degToRad{acosf(-1.0f) / 180.0f};
    float south{static_cast<float>(origin[1])};
    float spacing{static_cast<float>(origin[2])};
    std::vector<float> latitudeHost(ny);
    std::vector<float> latitudeNorthHost(ny);
    for (int row{0}; row < ny; row++){
        latitudeHost[row] = std::cosf((south + (row + 0.5f) * spacing) * degToRad);
        latitudeNorthHost[row] = std::cosf((south + (row + 1) * spacing) * degToRad);
    }

    //__constant__ memory lives on the GPU, so the CPU has to copy the values over
    if (cudaMemcpyToSymbol(latitudePreCalc, latitudeHost.data(), ny * sizeof(float)) != cudaSuccess ||
        cudaMemcpyToSymbol(latitudeNorthPreCalc, latitudeNorthHost.data(), ny * sizeof(float)) != cudaSuccess){
        std::cerr << "Could Not Copy Cosines To The GPU\n";
        return 1;
    }
    


    //Kernels on the same stream run in order, so each pass sees the finished results of the last one
    const int steps{static_cast<int>(std::ceil(simulatedSeconds / dt))};

    //Make the events up front, and wait for the GPU to finish setting up before starting the clock
    std::vector<StepEvents> events((steps + EVENT_SAMPLE_STEPS - 1) / EVENT_SAMPLE_STEPS);
    for (StepEvents& e : events){
        if (cudaEventCreate(&e.start) != cudaSuccess || cudaEventCreate(&e.middle) != cudaSuccess || cudaEventCreate(&e.end) != cudaSuccess){
            std::cerr << "Could Not Create CUDA Events\n";
            return 1;
        }
    }
    cudaDeviceSynchronize();
    const auto loopStart{Clock::now()};

    for (int step = 0; step < steps; ++step){
        StepEvents* timed{step % EVENT_SAMPLE_STEPS == 0 ? &events[step / EVENT_SAMPLE_STEPS] : nullptr};
        if (timed) cudaEventRecord(timed->start);
        WaveCalculationKernel<<<gridSize, blockSize>>>(eta_d, M_d, N_d, nx, ny, dt, origin[1], origin[2]);
        if (timed) cudaEventRecord(timed->middle);
        WaveMomentumKernel<<<gridSize, blockSize>>>(depth_d, eta_d, M_d, N_d, nx, ny, dt, origin[1], origin[2]);
        if (timed) cudaEventRecord(timed->end);

        //Only copies one float per buoy, the whole grid stays on the GPU
        if ((step + 1) % stepsPerSample == 0){
            for (size_t buoy = 0; buoy < buoyCells.size(); ++buoy){
                float height{0};
                cudaMemcpy(&height, eta_d + buoyCells[buoy], sizeof(float), cudaMemcpyDeviceToHost);
                simulated[buoy].push_back(height);
            }
        }
    }

    //Launch errors show up right away, errors inside the kernel only after a sync
    cudaError_t err{cudaGetLastError()};
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err != cudaSuccess){
        std::cerr << "Kernel Failed: " << cudaGetErrorString(err) << "\n";
        return 1;
    }

    const auto loopEnd{Clock::now()}; //The sync above means every kernel has finished

    //Copy the final wave back to the CPU
    cudaMemcpy(eta.data(), eta_d, bytes, cudaMemcpyDeviceToHost);
    const auto range{std::minmax_element(eta.begin(), eta.end())};
    std::cout << "Simulated " << steps * dt << " s in " << steps << " steps, wave is "
              << *range.first << " to " << *range.second << " m\n";

    //Compare with the real recordings
    const float maxDifference{BuoysComparisonFunction(simulated, stepsPerSample * dt, buoyPath)};
    if (maxDifference < 0) std::cerr << "Could Not Compare With The Buoys\n";
    else std::cout << "Max difference across all buoys: " << maxDifference << " m\n";

    //Benchmark results
    const auto programEnd{Clock::now()};
    std::vector<float> calculationTimes, momentumTimes; //Milliseconds
    for (StepEvents& e : events){
        float calculation{0}, momentum{0};
        if (cudaEventElapsedTime(&calculation, e.start, e.middle) != cudaSuccess ||
            cudaEventElapsedTime(&momentum, e.middle, e.end) != cudaSuccess){
            std::cerr << "Could Not Read CUDA Events\n";
            return 1;
        }
        calculationTimes.push_back(calculation);
        momentumTimes.push_back(momentum);
        cudaEventDestroy(e.start);
        cudaEventDestroy(e.middle);
        cudaEventDestroy(e.end);
    }
    const double loadTime{SecondsBetween(programStart, loadEnd)};
    const double setupTime{SecondsBetween(loadEnd, loopStart)};
    const double loopTime{SecondsBetween(loopStart, loopEnd)};
    const double totalTime{SecondsBetween(programStart, programEnd)};
    const double billionCellsPerSecond{static_cast<double>(cells) * steps / loopTime / 1e9};
    const double calculationMedian{Median(calculationTimes)};
    const double momentumMedian{Median(momentumTimes)};

    std::cout << "\nBENCHMARK: 3_cosine_tables\n"
              << "  CPU clock (std::chrono)\n"
              << "    Load file            " << loadTime << " s\n"
              << "    Setup                " << setupTime << " s\n"
              << "    Simulation loop      " << loopTime << " s (" << 1000 * loopTime / steps << " ms per step)\n"
              << "    Whole program        " << totalTime << " s\n"
              << "  GPU clock (CUDA events, median of " << events.size() << " steps)\n"
              << "    WaveCalculation      " << calculationMedian << " ms\n"
              << "    WaveMomentum         " << momentumMedian << " ms\n"
              << "  Cell updates           " << billionCellsPerSecond << " billion per second\n";

    if (argc > 2){
        std::ofstream csv(argv[2], std::ios::app);
        csv << "3_cosine_tables," << steps * dt << "," << steps << "," << loadTime << "," << setupTime << "," << loopTime << ","
            << totalTime << "," << calculationMedian << "," << momentumMedian << "," << billionCellsPerSecond << ","
            << *range.first << "," << *range.second << "\n";
        if (!csv) std::cerr << "Could Not Write " << argv[2] << "\n";
    }

    cudaFree(depth_d);
    cudaFree(eta_d);
    cudaFree(M_d);
    cudaFree(N_d);

    return 0;
}