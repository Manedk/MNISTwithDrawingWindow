#include "mnist/data_handler.hpp"
#include "mnist/constants.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <algorithm>
#include <random>
#include <map>
#include <cstring>

#ifdef USE_OPENCV
#include <opencv2/opencv.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#endif

namespace mnist {
    
    DataHandler::DataHandler(const std::string& images_directory, 
                            const std::string& labels_filename,
                            int num_classes)
        : images_dir(images_directory)
        , labels_file(labels_filename)
        , num_classes(num_classes)
        , train_percent(0.8)
        , test_percent(0.1)
        , validation_percent(0.1) {
        data_array.reserve(70000);
    }
    
    DataHandler::~DataHandler() {
        // Los unique_ptr se liberan automáticamente
    }
    
    void DataHandler::loadData() {
        std::cout << "Cargando datos desde " << images_dir << " y " << labels_file << std::endl;
        loadImagesAndLabels();
        splitData();
        normalizeData();
        std::cout << "Datos cargados exitosamente!" << std::endl;
    }
    
    void DataHandler::loadImagesAndLabels() {
        // Cargar etiquetas desde CSV
        std::map<std::string, int> label_map;
        std::ifstream label_file(labels_file);
        
        if (!label_file.is_open()) {
            std::cerr << "Error: No se pudo abrir el archivo de etiquetas: " << labels_file << std::endl;
            return;
        }
        
        std::string line;
        std::getline(label_file, line); // Saltar encabezado si existe
        
        while (std::getline(label_file, line)) {
            std::stringstream ss(line);
            std::string filename, label_str;
            
            if (std::getline(ss, filename, ',') && std::getline(ss, label_str)) {
                try {
                    int label = std::stoi(label_str);
                    label_map[filename] = label;
                } catch (const std::exception& e) {
                    std::cerr << "Error al parsear etiqueta para " << filename << std::endl;
                }
            }
        }
        label_file.close();
        
        // Cargar imágenes
        if (!std::filesystem::exists(images_dir)) {
            std::cerr << "Error: Directorio de imágenes no encontrado: " << images_dir << std::endl;
            return;
        }
        
        int loaded_count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(images_dir)) {
            if (entry.is_regular_file()) {
                std::string filename = entry.path().filename().string();
                auto it = label_map.find(filename);
                
                if (it != label_map.end()) {
                    // Leer imagen
                    std::vector<double> features = readImageFile(entry.path().string());
                    
                    if (!features.empty()) {
                        auto data = std::make_unique<Data>();
                        data->setFeatureVector(features);
                        data->setLabel(it->second);
                        data->setFileName(filename);
                        data->setClassVector(it->second, num_classes);
                        
                        data_array.push_back(std::move(data));
                        loaded_count++;
                    }
                }
            }
        }
        
        std::cout << "Cargadas " << loaded_count << " imágenes con etiquetas" << std::endl;
    }
    
    std::vector<double> DataHandler::readImageFile(const std::string& filepath) {
        std::vector<double> features;
        
#ifdef USE_OPENCV
        // Usar OpenCV para leer imágenes PNG, JPG, etc.
        cv::Mat image = cv::imread(filepath, cv::IMREAD_GRAYSCALE);
        
        if (image.empty()) {
            std::cerr << "Error: No se pudo cargar la imagen: " << filepath << std::endl;
            return features;
        }
        
        // Redimensionar a 28x28 si es necesario
        cv::Mat resized;
        if (image.rows != IMAGE_HEIGHT || image.cols != IMAGE_WIDTH) {
            cv::resize(image, resized, cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT));
        } else {
            resized = image;
        }
        
        // Convertir a vector de doubles normalizados
        features.reserve(IMAGE_SIZE);
        for (int i = 0; i < IMAGE_HEIGHT; ++i) {
            for (int j = 0; j < IMAGE_WIDTH; ++j) {
                unsigned char pixel = resized.at<unsigned char>(i, j);
                double normalized = static_cast<double>(pixel) / MAX_PIXEL_VALUE;
                features.push_back(normalized);
            }
        }
        
#else
        // Implementación básica para archivos binarios raw (fallback)
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error: No se pudo abrir la imagen: " << filepath << std::endl;
            return features;
        }
        
        // Leer datos binarios (asume imágenes 28x28 en formato raw)
        char buffer[IMAGE_SIZE];
        file.read(buffer, IMAGE_SIZE);
        
        if (file.gcount() == IMAGE_SIZE) {
            features.reserve(IMAGE_SIZE);
            for (int i = 0; i < IMAGE_SIZE; ++i) {
                double normalized = static_cast<unsigned char>(buffer[i]) / MAX_PIXEL_VALUE;
                features.push_back(normalized);
            }
        } else {
            std::cerr << "Advertencia: Archivo " << filepath << " no tiene el tamaño esperado (" 
                      << file.gcount() << " bytes leídos, esperados " << IMAGE_SIZE << ")" << std::endl;
        }
        
        file.close();
#endif
        
        return features;
    }
    
    void DataHandler::splitData() {
        // Mezclar los datos aleatoriamente
        std::random_device rd;
        std::mt19937 g(rd());
        std::shuffle(data_array.begin(), data_array.end(), g);
        
        int total_size = data_array.size();
        int train_size = static_cast<int>(total_size * train_percent);
        int test_size = static_cast<int>(total_size * test_percent);
        
        // Reservar espacio
        training_data.reserve(train_size);
        test_data.reserve(test_size);
        validation_data.reserve(total_size - train_size - test_size);
        
        // Dividir los datos
        for (int i = 0; i < total_size; ++i) {
            if (i < train_size) {
                training_data.push_back(std::move(data_array[i]));
            } else if (i < train_size + test_size) {
                test_data.push_back(std::move(data_array[i]));
            } else {
                validation_data.push_back(std::move(data_array[i]));
            }
        }
        
        // Limpiar el vector original
        data_array.clear();
    }
    
    void DataHandler::normalizeData() {
        // Los datos ya se normalizan al cargar las imágenes
        std::cout << "Datos normalizados" << std::endl;
    }
    
    void DataHandler::printSummary() const {
        std::cout << "\n=== Resumen del Dataset ===" << std::endl;
        std::cout << "Total de muestras: " << (training_data.size() + test_data.size() + validation_data.size()) << std::endl;
        std::cout << "Entrenamiento: " << training_data.size() << " muestras" << std::endl;
        std::cout << "Prueba: " << test_data.size() << " muestras" << std::endl;
        std::cout << "Validación: " << validation_data.size() << " muestras" << std::endl;
        std::cout << "Número de clases: " << num_classes << std::endl;
        std::cout << "===========================" << std::endl;
    }
    
    // Getters
    const std::vector<std::unique_ptr<Data>>& DataHandler::getTrainingData() const {
        return training_data;
    }
    
    const std::vector<std::unique_ptr<Data>>& DataHandler::getTestData() const {
        return test_data;
    }
    
    const std::vector<std::unique_ptr<Data>>& DataHandler::getValidationData() const {
        return validation_data;
    }
    
    const std::vector<std::unique_ptr<Data>>& DataHandler::getDataArray() const {
        static std::vector<std::unique_ptr<Data>> empty;
        return empty;
    }
    
    void DataHandler::setSplitPercentages(double train_pct, double test_pct, double val_pct) {
        train_percent = train_pct;
        test_percent = test_pct;
        validation_percent = val_pct;
    }
    
    void DataHandler::printDataSample(const Data& data) {
        data.printData();
    }
    
    int DataHandler::getTotalSamples() const {
        return training_data.size() + test_data.size() + validation_data.size();
    }
    
}
