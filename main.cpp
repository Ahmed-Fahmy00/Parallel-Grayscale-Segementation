#include <iostream>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unistd.h>
#include <omp.h>
#include <mpi.h>

#define STBI_NO_BMP
#define STBI_NO_PSD
#define STBI_NO_TGA
#define STBI_NO_GIF
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#define STBI_NO_LINEAR
#define STBI_NO_SIMD
#define STB_IMAGE_IMPLEMENTATION

using namespace std;
#include "src/include/stb_image.h"
#include "src/project_types.cpp"
#include "src/common/kmeans.cpp"
#include "src/common/grayscale.cpp"
#include "src/common/image_io.cpp"
#include "src/sequential.cpp"
#include "src/openmp.cpp"
#include "src/mpi.cpp"

const Mode EXECUTION_MODE = Mode::All;
const string INPUT_IMAGE_PATH = "datasets/input/10.jpg";
const string OUTPUT_DIRECTORY = "datasets/output";
const bool RGB_MODE = false; // false = grayscale, true = RGB
const int THREAD_COUNT = 4;
const int CLUSTER_COUNT = 6; // 0 = auto estimate K
const int MAX_ITERATIONS = 100;
const double TOLERANCE = 0.01;

// Barrier that sleeps between checks. A plain MPI_Barrier may busy-wait, so ranks waiting for
// rank 0 would take CPU from its sequential and OpenMP runs and distort the timing comparison.
void wait_for_all_ranks(){
    MPI_Request request;
    MPI_Ibarrier(MPI_COMM_WORLD, &request);
    int done = 0;
    MPI_Test(&request, &done, MPI_STATUS_IGNORE);
    while (!done) {
        usleep(1000);
        MPI_Test(&request, &done, MPI_STATUS_IGNORE);
    }
}

int main(int argc, char** argv){
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    // Parse and validate K-means configuration
    KMeansOptions options{CLUSTER_COUNT, MAX_ITERATIONS, TOLERANCE};
    if (options.clusters < 0 || options.max_iterations <= 0 || options.tolerance < 0.0) 
        throw runtime_error("K-means clusters must be non-negative (0 for auto), iterations positive, and tolerance non-negative");

    // Extract base filename for output prefix
    size_t slash_pos = INPUT_IMAGE_PATH.find_last_of("/\\");
    string filename = (slash_pos == string::npos) ? INPUT_IMAGE_PATH : INPUT_IMAGE_PATH.substr(slash_pos + 1);
    size_t dot_pos = filename.rfind('.');
    if (dot_pos != string::npos && dot_pos > 0) filename = filename.substr(0, dot_pos);    
    const string output_prefix = OUTPUT_DIRECTORY + "/" + filename + (RGB_MODE ? "_rgb_" : "_");
    
    Image image;
    if (rank == 0) {
        cout << "Loading image: " << INPUT_IMAGE_PATH << "\n";
        image = load_image(INPUT_IMAGE_PATH, RGB_MODE);
        cout << "Image loaded successfully (" << image.width << "x" << image.height << ", " 
                << image.pixels.size() / image.channels << " pixels)\n";
    }

    // Execute based on selected mode
    if (EXECUTION_MODE == Mode::Sequential) {
        if (rank == 0) {
            cout << "\n--- 1. Running Sequential ---\n";
            Image result = run_sequential(image, options);
            const string out_path = output_prefix + "sequential.png";
            save_image(result, out_path);
        }
    }
    else if (EXECUTION_MODE == Mode::OpenMP) {
        if (rank == 0) {
            cout << "\n--- 2. Running OpenMP ---\n";
            Image result = run_openmp(image, options, THREAD_COUNT);
            const string out_path = output_prefix + "openmp.png";
            save_image(result, out_path);
        }
    }
    else if (EXECUTION_MODE == Mode::Mpi) {
        if (rank == 0) cout << "\n--- 3. Running MPI ---\n";
        Image mpi_res = run_mpi(image, options);
        if (rank == 0 && !mpi_res.pixels.empty()) {
            const string mpi_out = output_prefix + "mpi.png";
            save_image(mpi_res, mpi_out);
        }
    }
    else if (EXECUTION_MODE == Mode::All) {
        // Run all three algorithms and compare results
        TimingResult seq_timing, omp_timing, mpi_timing;

        // 1. Run Sequential K-means
        Image seq_res, omp_res;
        if (rank == 0) {
            cout << "\n--- 1. Running Sequential ---\n";
            seq_res = run_sequential(image, options, &seq_timing);
            const string seq_out = output_prefix + "sequential.png";
            save_image(seq_res, seq_out);
        }

        // 2. Run OpenMP parallel K-means
        if (rank == 0) {
            cout << "\n--- 2. Running OpenMP ---\n";
            omp_res = run_openmp(image, options, THREAD_COUNT, &omp_timing);
            const string omp_out = output_prefix + "openmp.png";
            save_image(omp_res, omp_out);
        }

        // 3. Run MPI distributed K-means (other ranks sleep here until rank 0 finishes steps 1 and 2)
        wait_for_all_ranks();
        if (rank == 0) cout << "\n--- 3. Running MPI ---\n";
        Image mpi_res = run_mpi(image, options, &mpi_timing);
        if (rank == 0 && !mpi_res.pixels.empty()) {
            const string mpi_out = output_prefix + "mpi.png";
            save_image(mpi_res, mpi_out);
        }

        // Print detailed timing and performance comparison
        if (rank == 0) {
            cout << "\n--- Timing & Speedup Summary ---\n";
            cout << fixed << setprecision(2);
            cout << left << setw(12) << "Version" << setw(20) << "Workers" 
                    << right << setw(5) << "K" << setw(5) << "Iter" << setw(12) << "Time (ms)" 
                    << setw(10) << "Speedup" << setw(12) << "Efficiency\n";
            
            // Sequential baseline
            double speedup_seq = 1.0;
            double efficiency_seq = 100.0;
            cout << left << setw(12) << seq_timing.mode << setw(20) << "1 thread"
                    << right << setw(5) << seq_timing.clusters << setw(5) << seq_timing.iterations
                    << setw(12) << seq_timing.milliseconds << setw(9) << speedup_seq << "x"
                    << setw(11) << efficiency_seq << "%\n";
            
            // OpenMP performance
            if (omp_timing.milliseconds > 0.0 && seq_timing.milliseconds > 0.0) {
                double speedup_omp = seq_timing.milliseconds / omp_timing.milliseconds;
                double efficiency_omp = (speedup_omp / omp_timing.workers) * 100.0;
                cout << left << setw(12) << omp_timing.mode << setw(20) << (to_string(omp_timing.workers) + " threads")
                        << right << setw(5) << omp_timing.clusters << setw(5) << omp_timing.iterations
                        << setw(12) << omp_timing.milliseconds << setw(9) << speedup_omp << "x"
                        << setw(11) << efficiency_omp << "%\n";
            }
            
            // MPI performance
            if (mpi_timing.milliseconds > 0.0 && seq_timing.milliseconds > 0.0) {
                double speedup_mpi = seq_timing.milliseconds / mpi_timing.milliseconds;
                double efficiency_mpi = (speedup_mpi / mpi_timing.workers) * 100.0;
                cout << left << setw(12) << mpi_timing.mode << setw(20) << (to_string(mpi_timing.workers) + " processes")
                        << right << setw(5) << mpi_timing.clusters << setw(5) << mpi_timing.iterations
                        << setw(12) << mpi_timing.milliseconds << setw(9) << speedup_mpi << "x"
                        << setw(11) << efficiency_mpi << "%\n";
            }
        }
    }

    MPI_Finalize();
    return 0;
}
