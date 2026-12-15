# Parallel Grayscale Image Segmentation

This project segments an image with K-means in three ways: sequential, OpenMP, and MPI. In the default `Mode::All`, it runs the sequential and OpenMP versions on MPI rank 0, then runs the MPI version across all ranks. Rank 0 prints the output and writes the result images.

## Project files

```text
main.cpp                  Settings, MPI setup, and program flow
src/project_types.cpp     Image and timing data structures, mode enum
src/common/kmeans.cpp     Shared K-means and automatic cluster selection
src/common/grayscale.cpp  RGB to grayscale conversion
src/common/image_io.cpp   Image loading and PNG output
src/sequential.cpp        Sequential implementation
src/openmp.cpp            OpenMP implementation
src/mpi.cpp               MPI implementation
src/include/stb_image.h   Included image decoder
datasets/input/           Input images
datasets/output/          Generated segmented PNG files
```

The project includes its `.cpp` files from `main.cpp`, so build it by compiling `main.cpp` only. It does not currently parse command-line options; settings are constants near the top of `main.cpp`.

## Requirements

- Windows with MinGW `g++`
- OpenMP support in `g++` (`-fopenmp`)
- Microsoft MPI installed, including its headers and x64 library

The build command below uses the default Microsoft MPI installation path. If MPI is installed elsewhere, update the include and library paths.

## Build (Windows)

Open Command Prompt or PowerShell in the project folder, then run:

```powershell
g++ -O3 -fopenmp -I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" -I"." main.cpp -L"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64" -lmsmpi -o main.exe
```

## Run

From the project folder, launch four MPI processes:

```powershell
mpiexec -n 4 main.exe
```

Do not `cd Parallel-Grayscale-Segementation` if the command prompt is already in the project folder. If you are elsewhere, change directory using the full project path first:

```powershell
cd "C:\path\to\Parallel-Grayscale-Segementation"
```

The input and output paths are relative to the current working directory, so run from the project folder. The default input is `datasets/input/1.png`; the output folder `datasets/output` should exist.

## Settings

Edit these constants in `main.cpp` and rebuild to change the run:

| Setting            |        Current default | Purpose                                                   |
| ------------------ | ---------------------: | --------------------------------------------------------- |
| `EXECUTION_MODE`   |            `Mode::All` | Choose `All`, `Sequential`, `OpenMP`, or `Mpi`            |
| `INPUT_IMAGE_PATH` | `datasets/input/1.png` | Input image path                                          |
| `OUTPUT_DIRECTORY` |      `datasets/output` | Existing directory for result PNGs                        |
| `RGB_MODE`         |                `false` | `false` converts to grayscale; `true` clusters RGB values |
| `THREAD_COUNT`     |                    `4` | OpenMP thread count                                       |
| `CLUSTER_COUNT`    |                    `3` | Cluster count; zero selects it automatically              |
| `MAX_ITERATIONS`   |                  `100` | Maximum K-means iterations                                |
| `TOLERANCE`        |                 `0.01` | Centroid movement threshold for convergence               |

Automatic cluster selection tries candidate values up to 8. The actual K may be lower if the image has fewer distinct values or colours.

## Execution and outputs

- MPI is initialized once in `main` and finalized at the end.
- Only rank 0 loads the image, runs the sequential and OpenMP versions, saves files, and prints the summary.
- Every rank calls the MPI implementation; it distributes pixel data and gathers the segmented result on rank 0.
- In `Mode::All`, result files use names such as `1_sequential.png`, `1_openmp.png`, and `1_mpi.png` under `datasets/output`.
- In a single-version mode, only that version runs and writes its corresponding output. The timing comparison summary is printed only in `Mode::All`.
- OpenMP uses multiple threads within rank 0. Its thread count is set by `THREAD_COUNT`; the `mpiexec -n` value sets the number of MPI processes.

This is an image intensity/colour clustering project, not a semantic segmentation model: it does not require labeled images or segmentation masks.
