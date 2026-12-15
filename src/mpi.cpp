// MPI K-means segmentation (distributed memory, one process per share of pixels).
Image run_mpi(const Image& image, const KMeansOptions& options, TimingResult* timing_out = nullptr)
{
    // Get MPI rank and total number of processes
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Synchronize all processes and start timing
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();

    // Rank 0 validates image dimensions and broadcasts validation result
    int header[3] = {0, 0, 0};
    
    if (rank == 0) {
        header[0] = image.width;
        header[1] = image.height;
        header[2] = image.channels;
        
        // Validate on rank 0 first
        if (header[0] <= 0 || header[1] <= 0 || (header[2] != 1 && header[2] != 3)) {
            MPI_Abort(MPI_COMM_WORLD, 1);
            throw runtime_error("Invalid image dimensions or channel count");
        } else {
            const size_t total_pixels = static_cast<size_t>(header[0]) * header[1];
            if (total_pixels > static_cast<size_t>(numeric_limits<int>::max()) / header[2]) {
                MPI_Abort(MPI_COMM_WORLD, 2);
                throw runtime_error("Image is too large for MPI counts");
            }
        }
    }

    // Broadcast image dimensions to all ranks
    MPI_Bcast(header, 3, MPI_INT, 0, MPI_COMM_WORLD);
    const int width = header[0];
    const int height = header[1];
    const int channels = header[2];

    // ALL ranks can now calculate total_pixels
    const size_t total_pixels = static_cast<size_t>(width) * height;
    
    // ALL ranks validate the size (redundant on rank 0 but consistent)
    if (total_pixels > static_cast<size_t>(numeric_limits<int>::max()) / channels) {
        MPI_Abort(MPI_COMM_WORLD, 2);
        throw runtime_error("Image is too large for MPI counts");
    }

    // Calculate pixel distribution: evenly split, first (total % size) ranks get one extra
    vector<int> byte_counts(size);
    vector<int> byte_offsets(size);
    size_t pixel_offset = 0;
    for (int process = 0; process < size; ++process) {
        const size_t process_pixels = total_pixels / size + (static_cast<size_t>(process) < total_pixels % size ? 1 : 0);
        byte_counts[process] = static_cast<int>(process_pixels * channels);
        byte_offsets[process] = static_cast<int>(pixel_offset * channels);
        pixel_offset += process_pixels;
    }

    // Scatter image pixels: rank 0 distributes to all ranks
    const int local_bytes = byte_counts[rank];
    const size_t local_pixel_count = static_cast<size_t>(local_bytes / channels);
    vector<unsigned char> local_pixels(local_bytes);
    MPI_Scatterv(rank == 0 ? const_cast<unsigned char*>(image.pixels.data()) : nullptr, byte_counts.data(), byte_offsets.data(), 
                 MPI_UNSIGNED_CHAR, local_pixels.data(), local_bytes, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    // Each rank builds histogram of its pixels, rank 0 collects and sums all histograms
    const size_t table_size = histogram_table_size(channels);
    vector<double> local_histogram(table_size, 0.0);
    accumulate_histogram(local_pixels.data(), local_pixel_count, channels, local_histogram.data());
    vector<double> histogram(rank == 0 ? table_size : 0);
    MPI_Reduce(local_histogram.data(), rank == 0 ? histogram.data() : nullptr, static_cast<int>(table_size), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // Rank 0 chooses initial centroids, broadcasts to all ranks
    vector<double> centroids;
    int k = 0;
    if (rank == 0) {
        centroids = choose_initial_centroids(histogram, channels, options.clusters);
        k = cluster_count(centroids, channels);
    }
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (k <= 0) throw runtime_error("MPI could not choose any clusters");
    centroids.resize(static_cast<size_t>(k) * channels);
    MPI_Bcast(centroids.data(), k * channels, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Allocate buffers for local and global accumulators
    vector<int> local_labels(local_pixel_count);
    vector<double> local_accumulator(accumulator_size(k, channels));
    vector<double> global_accumulator(local_accumulator.size());

    // Lloyd iteration: all ranks compute in sync
    int iterations = 0;
    bool converged = false;
    while (!converged && iterations < options.max_iterations) {
        fill(local_accumulator.begin(), local_accumulator.end(), 0.0);
        // Each rank assigns its pixels to nearest centroid
        assign_and_accumulate(local_pixels.data(), local_pixel_count, channels, centroids, local_labels.data(), local_accumulator.data());

        // All ranks reduce local accumulators to global (sum across all ranks)
        MPI_Allreduce(local_accumulator.data(), global_accumulator.data(), static_cast<int>(local_accumulator.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        // All ranks compute same new centroids from global accumulator
        vector<double> next = update_centroids(global_accumulator, centroids, channels);
        converged = centroids_converged(centroids, next, options.tolerance, channels);
        centroids.swap(next);
        ++iterations;
    }

    // Each rank paints its pixels with cluster colors
    vector<unsigned char> local_segmented(local_bytes);
    const vector<unsigned char> palette = build_palette(centroids);  // Build once, reuse
    paint_segments(local_labels.data(), local_pixel_count, palette, channels, local_segmented.data());

    // Gather segmented image: all ranks send to rank 0 (creates full output image)
    Image result;
    if (rank == 0) result = build_image(width, height, channels);
    MPI_Gatherv(local_segmented.data(), local_bytes, MPI_UNSIGNED_CHAR, rank == 0 ? result.pixels.data() : nullptr,
                byte_counts.data(), byte_offsets.data(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    // Synchronize all processes before recording final timing
    MPI_Barrier(MPI_COMM_WORLD);
    const double elapsed_ms = (MPI_Wtime() - start) * 1000.0;
    
    // Rank 0 reports timing (other ranks return empty image)
    if (rank == 0) {
        TimingResult timing{"MPI", elapsed_ms, k, iterations, size};
        if (timing_out) *timing_out = timing;
        cout << "[MPI] K=" << k << ", " << iterations << " iterations, " << size << " processes, " << timing.milliseconds << " ms\n";
    }

    return result;
}
