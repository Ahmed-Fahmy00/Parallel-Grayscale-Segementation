// OpenMP K-means segmentation (shared memory).
const size_t OPENMP_BLOCK_PIXELS = 4096;
const size_t CACHE_LINE_DOUBLES = 64 / sizeof(double);

Image run_openmp(const Image& image, const KMeansOptions& options, int thread_count, TimingResult* timing_out = nullptr){
    // Set thread pool size for all parallel regions in this function
    if (thread_count > 0) omp_set_num_threads(thread_count);
    int actual_threads = 1;

    const auto start = chrono::steady_clock::now();

    const int channels = image.channels;
    const size_t pixel_count = image.pixel_count();
    const long long block_count = static_cast<long long>((pixel_count + OPENMP_BLOCK_PIXELS - 1) / OPENMP_BLOCK_PIXELS);

    // Build histogram in parallel: each thread fills its own histogram table, then sum all tables
    const size_t table_size = histogram_table_size(channels);
    vector<double> histogram(table_size, 0.0);
    {
        const int max_threads = omp_get_max_threads();
        vector<double> thread_tables(static_cast<size_t>(max_threads) * table_size);
        #pragma omp parallel
        {
            #pragma omp single
            actual_threads = omp_get_num_threads();
            
            // Each thread gets its own histogram table
            double* local = thread_tables.data() + static_cast<size_t>(omp_get_thread_num()) * table_size;
            fill(local, local + table_size, 0.0);

            // Threads process blocks (load balancing)
            #pragma omp for schedule(static)
            for (long long block = 0; block < block_count; ++block) {
                const size_t begin = static_cast<size_t>(block) * OPENMP_BLOCK_PIXELS;
                const size_t count = min(OPENMP_BLOCK_PIXELS, pixel_count - begin);
                accumulate_histogram(image.pixels.data() + begin * channels, count, channels, local);
            }

            // Sum all per-thread histograms into global histogram (parallel reduction)
            #pragma omp for schedule(static)
            for (long long i = 0; i < static_cast<long long>(table_size); ++i)
                for (int thread = 0; thread < actual_threads; ++thread)
                    histogram[i] += thread_tables[thread * table_size + i];
        }
    }
    // Choose initial centroids from histogram (auto K or requested K)
    vector<double> centroids = choose_initial_centroids(histogram, channels, options.clusters);
    const int k = cluster_count(centroids, channels);

    // Allocate buffers for labels and per-cluster sums
    vector<int> labels(pixel_count);
    vector<double> accumulator(accumulator_size(k, channels));

    // Allocate per-thread slots with cache-line padding to prevent false sharing
    const size_t slot = (accumulator.size() + CACHE_LINE_DOUBLES - 1) / CACHE_LINE_DOUBLES * CACHE_LINE_DOUBLES;
    vector<double> partial_storage(static_cast<size_t>(actual_threads) * slot + CACHE_LINE_DOUBLES);
    double* partial = partial_storage.data();
    while (reinterpret_cast<uintptr_t>(partial) % 64 != 0) ++partial;

    // Lloyd iteration: each thread processes pixels in parallel
    int iterations = 0;
    bool converged = false;
    while (!converged && iterations < options.max_iterations) {
        fill(partial, partial + static_cast<size_t>(actual_threads) * slot, 0.0);

        #pragma omp parallel
        {
            // Each thread gets its own cache-line-aligned accumulator slot
            double* local = partial + static_cast<size_t>(omp_get_thread_num()) * slot;

            // Threads process blocks and assign pixels to nearest centroid (static scheduling for cache locality)
            #pragma omp for schedule(static)
            for (long long block = 0; block < block_count; ++block) {
                const size_t begin = static_cast<size_t>(block) * OPENMP_BLOCK_PIXELS;
                const size_t count = min(OPENMP_BLOCK_PIXELS, pixel_count - begin);
                assign_and_accumulate(image.pixels.data() + begin * channels, count, channels, centroids, labels.data() + begin, local);
            }
        }

        // Parallel reduction: sum all per-thread accumulators into global accumulator
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < static_cast<long long>(accumulator.size()); ++i) {
            double sum = 0.0;
            for (int thread = 0; thread < actual_threads; ++thread)
                sum += partial[thread * slot + i];
            accumulator[i] = sum;
        }

        // Update centroids to cluster means and check convergence
        vector<double> next = update_centroids(accumulator, centroids, channels);
        converged = centroids_converged(centroids, next, options.tolerance, channels);
        centroids.swap(next);
        ++iterations;
    }

    // Create output image with cluster colors
    Image segmented = build_image(image.width, image.height, channels);
    const vector<unsigned char> palette = build_palette(centroids);

    // Paint segments in parallel
    #pragma omp parallel for schedule(static)
    for (long long block = 0; block < block_count; ++block) {
        const size_t begin = static_cast<size_t>(block) * OPENMP_BLOCK_PIXELS;
        const size_t count = min(OPENMP_BLOCK_PIXELS, pixel_count - begin);
        paint_segments(labels.data() + begin, count, palette, channels, segmented.pixels.data() + begin * channels);
    }

    // Record timing and output results
    const auto end = chrono::steady_clock::now();
    TimingResult timing{"OpenMP", chrono::duration<double, milli>(end - start).count(), k, iterations, actual_threads};
    if (timing_out) *timing_out = timing;
    cout << "[OpenMP] K=" << k << ", " << iterations << " iterations, " << actual_threads << " threads, " << timing.milliseconds << " ms\n";
    
    return segmented;
}
