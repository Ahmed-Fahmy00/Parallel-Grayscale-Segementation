// K-Means building blocks shared by sequential, OpenMP and MPI versions.
// All versions run Lloyd iteration: assign pixels to nearest centroid, update centroids, check convergence.

const int MAX_AUTO_CLUSTERS = 8;        // largest K tried by the automatic estimate
const int HISTOGRAM_ITERATIONS = 50;    // K-means passes per candidate K when estimating
const int RGB_HISTOGRAM_BITS = 5;       // bits kept per channel when binning RGB colours

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

// Get the number of clusters from the centroids vector.
int cluster_count(const vector<double>& centroids, int channels){
    return static_cast<int>(centroids.size() / channels);
}

// Calculate the size of an accumulator buffer for the given cluster and channel count.
size_t accumulator_size(int clusters, int channels){
    return static_cast<size_t>(clusters) * (channels + 1);
}

// Find the index of the centroid nearest to point using squared Euclidean distance.
template <typename T>
int nearest_centroid(const T* point, const double* centroids, int clusters, int channels, double* distance_out = nullptr){
    int best = 0;
    double best_distance = numeric_limits<double>::max();
    for (int cluster = 0; cluster < clusters; ++cluster) {
        const double* centroid = centroids + static_cast<size_t>(cluster) * channels;
        double distance = 0.0;
        for (int channel = 0; channel < channels; ++channel) {
            const double difference = point[channel] - centroid[channel];
            distance += difference * difference;
        }
        if (distance < best_distance) {
            best_distance = distance;
            best = cluster;
        }
    }
    if (distance_out) *distance_out = best_distance;
    return best;
}

// ============================================================================
// HISTOGRAM FUNCTIONS
// ============================================================================

// Determine histogram bit depth based on channel count.
int histogram_bits(int channels){
    return channels == 1 ? 8 : RGB_HISTOGRAM_BITS;
}

// Calculate number of bins in the histogram.
size_t histogram_bin_count(int channels){
    return static_cast<size_t>(1) << (histogram_bits(channels) * channels);
}

// Calculate the size of a histogram table (counts + sums).
size_t histogram_table_size(int channels){
    return histogram_bin_count(channels) * (channels + 1);
}

// Accumulate histogram from pixel buffer into histogram table.
void accumulate_histogram(const unsigned char* pixels, size_t count, int channels, double* table){
    const int bits = histogram_bits(channels);
    const int dropped_bits = 8 - bits;
    double* counts = table;
    double* sums = table + histogram_bin_count(channels);

    for (size_t i = 0; i < count; ++i) {
        const unsigned char* pixel = pixels + i * channels;
        // Compute bin index by reducing each channel to histogram_bits precision
        size_t bin = 0;
        for (int channel = 0; channel < channels; ++channel)
            bin = (bin << bits) | (pixel[channel] >> dropped_bits);
        counts[bin] += 1.0;
        for (int channel = 0; channel < channels; ++channel)
            sums[bin * channels + channel] += pixel[channel];
    }
}

// ============================================================================
// COLOR HISTOGRAM STRUCT
// ============================================================================

struct ColorHistogram {
    int channels = 1;
    vector<double> colors;
    vector<double> weights;

    size_t size() const { return weights.size(); }
    const double* color(size_t bin) const { return colors.data() + bin * channels; }
};

// Extract non-empty bins from histogram table into compact ColorHistogram.
ColorHistogram compress_histogram(const vector<double>& table, int channels){
    const size_t bin_count = histogram_bin_count(channels);
    const double* counts = table.data();
    const double* sums = table.data() + bin_count;

    // Histogram: counts in first half, sums in second half
    ColorHistogram histogram;
    histogram.channels = channels;
    for (size_t bin = 0; bin < bin_count; ++bin) {
        if (counts[bin] <= 0.0) continue;
        histogram.weights.push_back(counts[bin]);
        for (int channel = 0; channel < channels; ++channel)
            histogram.colors.push_back(sums[bin * channels + channel] / counts[bin]);
    }
    return histogram;
}

// ============================================================================
// CENTROID SEEDING
// ============================================================================

// Seed centroids using weighted farthest-point selection (k-means++ greedy form).
vector<double> seed_centroids(const ColorHistogram& histogram, int k){
    const int channels = histogram.channels;
    const size_t bins = histogram.size();
    vector<double> centroids;
    if (bins == 0 || k <= 0) return centroids;

    // Start with the most frequent color
    const size_t first = static_cast<size_t>(
        max_element(histogram.weights.begin(), histogram.weights.end()) - histogram.weights.begin());
    centroids.insert(centroids.end(), histogram.color(first), histogram.color(first) + channels);

    vector<double> nearest_distance(bins);
    for (size_t bin = 0; bin < bins; ++bin)
        nearest_centroid(histogram.color(bin), centroids.data(), 1, channels, &nearest_distance[bin]);

    // Greedily add remaining centroids
    while (cluster_count(centroids, channels) < k) {
        // Find bin with highest score = frequency * distance to nearest centroid
        size_t chosen = bins;
        double best_score = 0.0;
        for (size_t bin = 0; bin < bins; ++bin) {
            const double score = histogram.weights[bin] * nearest_distance[bin];
            if (score > best_score) {
                best_score = score;
                chosen = bin;
            }
        }
        if (chosen == bins) break;

        // Add chosen bin as new centroid and update distances
        const double* added = histogram.color(chosen);
        centroids.insert(centroids.end(), added, added + channels);
        for (size_t bin = 0; bin < bins; ++bin) {
            double distance = 0.0;
            nearest_centroid(histogram.color(bin), added, 1, channels, &distance);
            nearest_distance[bin] = min(nearest_distance[bin], distance);
        }
    }
    return centroids;
}

// ============================================================================
// HISTOGRAM CLUSTERING
// ============================================================================

// Run weighted K-means on histogram bins and return sum of squared errors.
double cluster_histogram(const ColorHistogram& histogram, vector<double>& centroids, int max_iterations){
    const int channels = histogram.channels;
    const int k = cluster_count(centroids, channels);
    double sse = 0.0;

    for (int iteration = 0; iteration <= max_iterations; ++iteration) {
        // Assignment step: accumulate weighted sums per cluster
        vector<double> sums(static_cast<size_t>(k) * channels, 0.0);
        vector<double> weights(k, 0.0);
        sse = 0.0;
        for (size_t bin = 0; bin < histogram.size(); ++bin) {
            double distance = 0.0;
            const int cluster = nearest_centroid(histogram.color(bin), centroids.data(), k, channels, &distance);
            sse += histogram.weights[bin] * distance;
            weights[cluster] += histogram.weights[bin];
            for (int channel = 0; channel < channels; ++channel)
                sums[cluster * channels + channel] += histogram.weights[bin] * histogram.color(bin)[channel];
        }
        if (iteration == max_iterations) break;

        // Update step: move centroids to weighted mean of assigned bins
        bool moved = false;
        for (int cluster = 0; cluster < k; ++cluster) {
            if (weights[cluster] <= 0.0) continue;
            for (int channel = 0; channel < channels; ++channel) {
                const double next = sums[cluster * channels + channel] / weights[cluster];
                if (fabs(next - centroids[cluster * channels + channel]) > 1e-3) moved = true;
                centroids[cluster * channels + channel] = next;
            }
        }
        if (!moved) break;
    }
    return sse;
}

// ============================================================================
// AUTOMATIC K SELECTION
// ============================================================================

// Choose K automatically using elbow method on histogram SSE curve.
int estimate_optimal_k(const ColorHistogram& histogram){
    const int max_k = static_cast<int>(min<size_t>(MAX_AUTO_CLUSTERS, histogram.size()));
    if (max_k <= 2) return max(max_k, 1);

    // Build SSE curve: test each K value
    vector<double> sse(max_k + 1, 0.0);
    for (int k = 1; k <= max_k; ++k) {
        vector<double> centroids = seed_centroids(histogram, k);
        sse[k] = cluster_histogram(histogram, centroids, HISTOGRAM_ITERATIONS);
        if (k > 1) sse[k] = min(sse[k], sse[k - 1]);
    }

    // Find elbow point with highest score
    const double sse_range = sse[1] - sse[max_k];
    if (sse_range <= 1e-9) return 1;

    int best_k = 2;
    double best_score = -numeric_limits<double>::max();
    for (int k = 2; k < max_k; ++k) {
        const double x = static_cast<double>(k - 1) / (max_k - 1);
        const double y = (sse[k] - sse[max_k]) / sse_range;
        const double score = (1.0 - x) - y;
        if (score > best_score) {
            best_score = score;
            best_k = k;
        }
    }
    return best_k;
}

// Resolve K and return initial centroids from histogram (rank 0 only).
vector<double> choose_initial_centroids(const vector<double>& histogram_table, int channels, int requested_clusters){
    const ColorHistogram histogram = compress_histogram(histogram_table, channels);
    const int k = requested_clusters > 0 ? requested_clusters : estimate_optimal_k(histogram);
    return seed_centroids(histogram, k);
}

// ============================================================================
// LLOYD ITERATION KERNELS
// ============================================================================

// Specialized hot loop for fixed channel count to allow compiler unrolling.
template <int CHANNELS>
void assign_and_accumulate_fixed(const unsigned char* pixels, size_t count, const double* centroids, int k, int* labels, double* sums, double* counts){
    for (size_t i = 0; i < count; ++i) {
        const unsigned char* pixel = pixels + i * CHANNELS;
        int best = 0;
        double best_distance = numeric_limits<double>::max();
        for (int cluster = 0; cluster < k; ++cluster) {
            double distance = 0.0;
            for (int channel = 0; channel < CHANNELS; ++channel) {
                const double difference = pixel[channel] - centroids[cluster * CHANNELS + channel];
                distance += difference * difference;
            }
            if (distance < best_distance) {
                best_distance = distance;
                best = cluster;
            }
        }
        labels[i] = best;
        counts[best] += 1.0;
        for (int channel = 0; channel < CHANNELS; ++channel) sums[best * CHANNELS + channel] += pixel[channel];
    }
}

// Assign pixels to nearest centroid and accumulate sums per cluster.
void assign_and_accumulate(const unsigned char* pixels, size_t count, int channels, const vector<double>& centroids, int* labels, double* accumulator){
    const int k = cluster_count(centroids, channels);
    double* sums = accumulator;
    double* counts = accumulator + static_cast<size_t>(k) * channels;
    // Dispatches to template specialization for channels=1 or channels=3 for compiler unrolling
    if (channels == 1)
        assign_and_accumulate_fixed<1>(pixels, count, centroids.data(), k, labels, sums, counts);
    else
        assign_and_accumulate_fixed<3>(pixels, count, centroids.data(), k, labels, sums, counts);
}

// Update centroids to cluster means from accumulated sums.
vector<double> update_centroids(const vector<double>& accumulator, const vector<double>& previous, int channels){
    const int k = cluster_count(previous, channels);
    const double* counts = accumulator.data() + static_cast<size_t>(k) * channels;
    vector<double> next = previous;
    // Each centroid = sum / count per channel; keep previous position if cluster is empty
    for (int cluster = 0; cluster < k; ++cluster) {
        if (counts[cluster] <= 0.0) continue;
        for (int channel = 0; channel < channels; ++channel)
            next[cluster * channels + channel] = accumulator[cluster * channels + channel] / counts[cluster];
    }
    return next;
}

// Check if centroids converged within tolerance threshold.
bool centroids_converged(const vector<double>& previous, const vector<double>& current, double tolerance, int channels){
    if (previous.size() != current.size() || channels <= 0) return false;

    // Check Euclidean distance for each centroid; return true if all moved less than tolerance
    for (size_t cluster = 0; cluster < previous.size() / channels; ++cluster) {
        double distance_squared = 0.0;
        for (int channel = 0; channel < channels; ++channel) {
            const double difference = current[cluster * channels + channel] - previous[cluster * channels + channel];
            distance_squared += difference * difference;
        }
        if (sqrt(distance_squared) > tolerance) return false;
    }
    return true;
}

// ============================================================================
// OUTPUT GENERATION
// ============================================================================

// Clamp double value to [0, 255] and round to nearest byte.
unsigned char clamp_to_byte(double value){
    return static_cast<unsigned char>(round(min(255.0, max(0.0, value))));
}

// Build palette of cluster colors from centroids.
vector<unsigned char> build_palette(const vector<double>& centroids){
    vector<unsigned char> palette(centroids.size());
    // Convert each centroid to byte with rounding and clamping to [0,255]
    for (size_t i = 0; i < centroids.size(); ++i) palette[i] = clamp_to_byte(centroids[i]);
    return palette;
}

// Replace each pixel with its cluster color.
void paint_segments(const int* labels, size_t count, const vector<unsigned char>& palette, int channels, unsigned char* output){
    // Look up each pixel's cluster label and copy color from palette to output
    for (size_t i = 0; i < count; ++i) {
        const unsigned char* color = palette.data() + static_cast<size_t>(labels[i]) * channels;
        for (int channel = 0; channel < channels; ++channel) output[i * channels + channel] = color[channel];
    }
}
