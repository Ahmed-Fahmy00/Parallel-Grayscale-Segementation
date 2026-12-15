// Shared image validation helpers, implemented in src/common/image_io.cpp.
void validate_raw_image(const unsigned char* data, int width, int height, int channels, const string& context = "Image");
void validate_image(const Image& image, const string& context = "Image", bool check_buffer = true);

// Convert RGB color to grayscale using ITU-R BT.601 luma weights.
// Formula: 0.299*R + 0.587*G + 0.114*B, with rounding.
unsigned char rgb_to_gray(unsigned char red, unsigned char green, unsigned char blue){
    return static_cast<unsigned char>(0.299 * red + 0.587 * green + 0.114 * blue + 0.5);
}

// Convert raw RGB image to grayscale Image object.
Image convert_raw_to_grayscale(const unsigned char* data, int width, int height, int channels){
    validate_raw_image(data, width, height, channels, "convert_raw_to_grayscale");
    
    Image gray;
    gray.width = width;
    gray.height = height;
    gray.channels = 1;
    const size_t pixel_count = gray.pixel_count();
    gray.pixels.resize(pixel_count);

    for (size_t i = 0; i < pixel_count; ++i) {
        const unsigned char* pixel = data + i * channels;
        gray.pixels[i] = channels >= 3 ? rgb_to_gray(pixel[0], pixel[1], pixel[2]) : pixel[0];
    }
    
    validate_image(gray, "convert_raw_to_grayscale output");
    return gray;
}
