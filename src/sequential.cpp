// Sequential K-means segmentation.
Image run_sequential(const Image& image, const KMeansOptions& options, TimingResult* timing_out = nullptr){
    const auto start = chrono::steady_clock::now();

    const int channels = image.channels;
    const size_t pixel_count = image.pixel_count();

    // Build histogram of all pixels (1 pass over image)
    vector<double> histogram(histogram_table_size(channels), 0.0);
    accumulate_histogram(image.pixels.data(), pixel_count, channels, histogram.data());

    // Choose initial centroids from histogram (auto K or requested K)
    vector<double> centroids = choose_initial_centroids(histogram, channels, options.clusters);
    const int k = cluster_count(centroids, channels);

    // Allocate buffers for labels and per-cluster sums
    vector<int> labels(pixel_count);
    vector<double> accumulator(accumulator_size(k, channels));

    // Lloyd iteration: assign pixels to nearest centroid, update centroids
    int iterations = 0;
    bool converged = false;
    while (!converged && iterations < options.max_iterations) {
        fill(accumulator.begin(), accumulator.end(), 0.0);
        // Assign each pixel to nearest centroid and accumulate sums per cluster
        assign_and_accumulate(image.pixels.data(), pixel_count, channels, centroids, labels.data(), accumulator.data());

        // Update centroids to cluster means
        vector<double> next = update_centroids(accumulator, centroids, channels);
        // Check if centroids converged within tolerance
        converged = centroids_converged(centroids, next, options.tolerance, channels);
        centroids.swap(next);
        ++iterations;
    }

    // Create output image with cluster colors
    Image segmented = build_image(image.width, image.height, channels);
    // Replace each pixel with its cluster's mean color
    paint_segments(labels.data(), pixel_count, build_palette(centroids), channels, segmented.pixels.data());

    // Record timing and output results
    const auto end = chrono::steady_clock::now();
    TimingResult timing{"Sequential", chrono::duration<double, milli>(end - start).count(), k, iterations, 1};
    if (timing_out) *timing_out = timing;
    cout << "[Sequential] K=" << k << ", " << iterations << " iterations, " << timing.milliseconds << " ms\n";
    
    return segmented;
}
