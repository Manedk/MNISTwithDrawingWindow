#ifndef MNIST_CONSTANTS_HPP
#define MNIST_CONSTANTS_HPP

namespace mnist {
    // Dimensiones de las imágenes MNIST
    constexpr int IMAGE_WIDTH = 28;
    constexpr int IMAGE_HEIGHT = 28;
    constexpr int IMAGE_SIZE = IMAGE_WIDTH * IMAGE_HEIGHT;
    
    // Número de clases (dígitos 0-9)
    constexpr int NUM_CLASSES = 10;
    
    // Valores máximos para normalización
    constexpr double MAX_PIXEL_VALUE = 255.0;
    
    // Rutas por defecto
    constexpr const char* DEFAULT_TRAIN_IMAGES_DIR = "data/train/";
    constexpr const char* DEFAULT_TEST_IMAGES_DIR = "data/test/";
    constexpr const char* DEFAULT_TRAIN_LABELS_FILE = "data/train_labels.csv";
    constexpr const char* DEFAULT_TEST_LABELS_FILE = "data/test_labels.csv";
}

#endif // MNIST_CONSTANTS_HPP