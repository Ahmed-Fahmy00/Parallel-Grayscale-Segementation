enum class Mode { All, Mpi, OpenMP, Sequential };

struct Image {
    int width = 0;
    int height = 0;
    int channels = 1;               // 1 = grayscale, 3 = RGB
    vector<unsigned char> pixels;   // row-major, interleaved channels

    size_t pixel_count() const { return static_cast<size_t>(width) * height; }
};

struct KMeansOptions {
    int clusters = 0;               // 0 = estimate K automatically
    int max_iterations = 100;
    double tolerance = 0.01;        // stop when no centroid moves further than this
};

struct TimingResult {
    string mode;
    double milliseconds = 0.0;
    int clusters = 0;               // K actually used
    int iterations = 0;             // K-means passes performed
    int workers = 1;                // threads (OpenMP) or processes (MPI)
};
