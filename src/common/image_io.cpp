// Validate raw image data (pointer, dimensions, channel count) before conversion.
void validate_raw_image(const unsigned char* data, int width, int height, int channels, const string& context){
    if (!data)
        throw runtime_error(context + ": Null pointer for image data");
    
    if (width <= 0 || height <= 0)
        throw runtime_error(context + ": Invalid dimensions (" + to_string(width) + "x" + to_string(height) + ")");
    
    if (channels <= 0 || channels > 4)
        throw runtime_error(context + ": Invalid channel count (" + to_string(channels) + ")");
}

// Validate complete Image object (dimensions, channels, and optionally pixel buffer size).
void validate_image(const Image& image, const string& context, bool check_buffer){
    if (image.width <= 0 || image.height <= 0)
        throw runtime_error(context + ": Invalid dimensions (" + to_string(image.width) + "x" + to_string(image.height) + ")");
    
    if (image.channels != 1 && image.channels != 3)
        throw runtime_error(context + ": Invalid channel count (" + to_string(image.channels) + ", expected 1 or 3)");
    
    if (check_buffer) {
        const size_t expected_bytes = static_cast<size_t>(image.width) * image.height * image.channels;
        if (image.pixels.size() != expected_bytes)
            throw runtime_error(context + ": Pixel buffer size mismatch (got " + to_string(image.pixels.size()) + 
                              ", expected " + to_string(expected_bytes) + ")");
    }
}

// Create Image object with optional pixel data.
// Allocates buffer and optionally initializes from provided data or zeros.
Image build_image(int width, int height, int channels, const unsigned char* data = nullptr){
    if (width <= 0 || height <= 0 || (channels != 1 && channels != 3))
        throw runtime_error("Invalid image dimensions or channel count");
    
    Image image;
    image.width = width;
    image.height = height;
    image.channels = channels;
    const size_t total_bytes = static_cast<size_t>(width) * height * channels;
    
    if (data) {
        image.pixels.assign(data, data + total_bytes);
    } else {
        image.pixels.resize(total_bytes, 0);
    }
    
    validate_image(image, "build_image output");
    return image;
}

// Load image from file using STB image library.
// Returns grayscale (1 channel) by default or RGB (3 channels) if rgb_mode is true.
Image load_image(const string& path, bool rgb_mode){
    int width = 0, height = 0;
    unsigned char* loaded = stbi_load(path.c_str(), &width, &height, nullptr, 3);
    if (!loaded)
        throw runtime_error("Failed to load image from path: " + path + " (Reason: " + string(stbi_failure_reason()) + ")");

    unique_ptr<unsigned char, decltype(&stbi_image_free)> data(loaded, stbi_image_free);
    if (rgb_mode)
        return build_image(width, height, 3, data.get());

    return convert_raw_to_grayscale(data.get(), width, height, 3);
}

// Save Image to PNG file with comprehensive validation and custom PNG encoding.
// Encodes as 8-bit PNG with Deflate compression, includes CRC validation for integrity.
void save_image(const Image& image, const string& path){
    // Validate image before writing
    validate_image(image, "save_image input");
    
    // Ensure path ends with .png extension
    string final_path = path;
    const auto dot_pos = final_path.rfind('.');
    final_path = (dot_pos != string::npos ? final_path.substr(0, dot_pos) : final_path) + ".png";

    ofstream out(final_path, ios::binary);
    if (!out)
        throw runtime_error("Failed to save image to path: " + final_path);
    
    // Helper: Write 32-bit big-endian value to buffer
    auto put_be32 = [](vector<uint8_t>& buf, uint32_t v) {
        for (int s = 24; s >= 0; s -= 8) buf.push_back(static_cast<uint8_t>((v >> s) & 0xFF));
    };

    // Helper: Write PNG chunk with type, body, and CRC checksum
    auto write_chunk = [&](const char type[4], const vector<uint8_t>& body) {
        // Write 4-byte big-endian length
        vector<uint8_t> len_buf;
        put_be32(len_buf, static_cast<uint32_t>(body.size()));
        out.write(reinterpret_cast<const char*>(len_buf.data()), 4);

        // Write chunk type (4 bytes) + body
        vector<uint8_t> chunk(type, type + 4);
        chunk.insert(chunk.end(), body.begin(), body.end());
        out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<streamsize>(chunk.size()));

        // Calculate CRC32 checksum over type + body
        uint32_t crc = 0xFFFFFFFFu;
        for (uint8_t b : chunk) {
            crc ^= b;
            for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xEDB88320u & -(crc & 1u));
        }
        // Write CRC as 4-byte big-endian (CRC is inverted)
        vector<uint8_t> crc_buf;
        put_be32(crc_buf, ~crc);
        out.write(reinterpret_cast<const char*>(crc_buf.data()), 4);
    };

    // PNG signature: identifies file as PNG format
    const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    out.write(reinterpret_cast<const char*>(sig), 8);

    // IHDR (Image Header) chunk: width, height, bit depth, color type
    vector<uint8_t> ihdr;
    put_be32(ihdr, static_cast<uint32_t>(image.width));       // Image width
    put_be32(ihdr, static_cast<uint32_t>(image.height));      // Image height
    ihdr.insert(ihdr.end(), {8,                               // 8 bits per channel
                             static_cast<uint8_t>(image.channels == 1 ? 0 : 2),  // 0=grayscale, 2=RGB
                             0, 0, 0});                        // compression, filter, interlace (all 0)
    write_chunk("IHDR", ihdr);

    // IDAT (Image Data) chunk: pixel rows with filter byte (0 = no filter)
    const size_t row_bytes = static_cast<size_t>(image.width) * image.channels;
    vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(image.height) * (1 + row_bytes));
    for (int y = 0; y < image.height; ++y) {
        raw.push_back(0);  // Filter type 0 (None) for this scanline
        const size_t off = static_cast<size_t>(y) * row_bytes;
        raw.insert(raw.end(), image.pixels.begin() + off, image.pixels.begin() + off + row_bytes);
    }

    // Adler-32 checksum over uncompressed data (used in Deflate wrapper)
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }

    // Deflate compression: zlib header (0x78 0x01) + blocks + Adler-32 checksum
    vector<uint8_t> idat = {0x78, 0x01};  // zlib header for no-dict Deflate
    for (size_t pos = 0; pos < raw.size(); ) {
        // Write uncompressed block header (Deflate format)
        const uint16_t len = static_cast<uint16_t>(min<size_t>(65535, raw.size() - pos));
        const uint16_t nlen = static_cast<uint16_t>(~len);  // Bitwise NOT of length
        const uint8_t last = (pos + len >= raw.size()) ? 0x01 : 0x00;  // Final block flag
        idat.insert(idat.end(), {last,
            static_cast<uint8_t>(len & 0xFF), static_cast<uint8_t>(len >> 8),
            static_cast<uint8_t>(nlen & 0xFF), static_cast<uint8_t>(nlen >> 8)});
        idat.insert(idat.end(), raw.begin() + pos, raw.begin() + pos + len);
        pos += len;
    }
    // Append Adler-32 checksum in big-endian order
    put_be32(idat, (s2 << 16) | s1);
    write_chunk("IDAT", idat);
    
    // IEND chunk: signals end of PNG (empty body)
    write_chunk("IEND", {});

    if (!out.good())
        throw runtime_error("Failed to save image to path: " + final_path);
}
