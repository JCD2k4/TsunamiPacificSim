#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

constexpr float g{9.81f}; //Gravity
constexpr float cellDiff{1850.0f}; // THe difference in meters between the 2 cell centers
constexpr double earthRadius{6371000.0}; //Meters
constexpr double cflSafety{0.8}; //Use 80% of the largest stable time step
constexpr float simulatedSeconds{3600.0f}; //How much time after the earthquake to simulate

//Picks the time step in seconds. Runs once on the CPU, before the time loop
//dt <= 1 / (sqrt(g * h) * sqrt(1/dx^2 + 1/dy^2)), checked for every cell
//south and spacing are in degrees, straight from the file header
float CalculateCFLCondition(const std::vector<float>& depth, int nx, int ny, double south, double spacing){
    const double degToRad{std::acos(-1.0) / 180.0};
    const double dy{earthRadius * spacing * degToRad}; //Same for every row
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

    return static_cast<float>(cflSafety * smallestDt);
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
void WaveCalculationKernel(float* eta, const float* M, const float* N, int nx, int ny, float dt){

    unsigned int col{blockDim.x * blockIdx.x + threadIdx.x}; //might have to adjust for longitude
    unsigned int row{blockDim.y * blockIdx.y + threadIdx.y}; //might have to adjust for latitude

    if (col < nx && row < ny){
        float dx{cellDiff}; //the east and west faces are one cell apart
        float dy{cellDiff}; //the north and south faces are one cell apart

        //A cell's west face is its west neighbor's east face, same idea for south
        //Nothing flows in through the west and south edges of the map
        float M_east{M[row * nx + col]};
        float M_west{0};
        float N_north{N[row * nx + col]};
        float N_south{0};

        if (col > 0) M_west = M[row * nx + col - 1];
        if (row > 0) N_south = N[(row - 1) * nx + col];

        eta[row * nx + col] -= dt * ((M_east - M_west) / dx + (N_north - N_south) / dy);
    }

}

//Pass 2: update M and N from the new eta on either side of each face
//Has to run after pass 1 has finished for the whole grid
__global__
void WaveMomentumKernel(const float* depth, const float* eta, float* M, float* N, int nx, int ny, float dt){

    unsigned int col{blockDim.x * blockIdx.x + threadIdx.x};
    unsigned int row{blockDim.y * blockIdx.y + threadIdx.y};

    if (col < nx && row < ny){
        float dx{cellDiff}; //one cell apart when finding M
        float dy{cellDiff}; //one cell apart when finding N

        float h_center{depth[row * nx + col]};
        float eta_center{eta[row * nx + col]};

        //M and N start at 0 and are only changed on faces with water on both sides
        //So coastlines and the edges of the map act like walls and reflect the wave
        if (col < nx - 1){
            float h_east{depth[row * nx + col + 1]};
            if (h_center > 0 && h_east > 0){
                float east_face{(h_center + h_east) / 2};
                M[row * nx + col] -= dt * g * east_face * (eta[row * nx + col + 1] - eta_center) / dx;
            }
        }

        if (row < ny - 1){
            float h_north{depth[(row + 1) * nx + col]};
            if (h_center > 0 && h_north > 0){
                float north_face{(h_center + h_north) / 2};
                N[row * nx + col] -= dt * g * north_face * (eta[(row + 1) * nx + col] - eta_center) / dy;
            }
        }
    }

}


int main(){

    //Open Pacific 1 Minute in Binary mode
    std::ifstream file("../data/pacific_1min.bin", std::ios::binary);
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
    
    //Kernels on the same stream run in order, so each pass sees the finished results of the last one
    const int steps{static_cast<int>(std::ceil(simulatedSeconds / dt))};
    for (int step = 0; step < steps; ++step){
        WaveCalculationKernel<<<gridSize, blockSize>>>(eta_d, M_d, N_d, nx, ny, dt);
        WaveMomentumKernel<<<gridSize, blockSize>>>(depth_d, eta_d, M_d, N_d, nx, ny, dt);
    }

    //Launch errors show up right away, errors inside the kernel only after a sync
    cudaError_t err{cudaGetLastError()};
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err != cudaSuccess){
        std::cerr << "Kernel Failed: " << cudaGetErrorString(err) << "\n";
        return 1;
    }

    //Copy the final wave back to the CPU
    cudaMemcpy(eta.data(), eta_d, bytes, cudaMemcpyDeviceToHost);
    const auto range{std::minmax_element(eta.begin(), eta.end())};
    std::cout << "Simulated " << steps * dt << " s in " << steps << " steps, wave is "
              << *range.first << " to " << *range.second << " m\n";

    cudaFree(depth_d);
    cudaFree(eta_d);
    cudaFree(M_d);
    cudaFree(N_d);

    return 0;
}