#include "mnist/data.hpp"
#include "mnist/constants.hpp"
#include <iostream>
#include <iomanip>

namespace mnist {
    
    Data::Data() : label(0) {
        feature_vector.reserve(IMAGE_SIZE);
        class_vector.resize(NUM_CLASSES, 0.0);
    }
    
    Data::Data(const std::vector<double>& features, int lbl) 
        : feature_vector(features), label(lbl) {
        class_vector.resize(NUM_CLASSES, 0.0);
        if (lbl >= 0 && lbl < NUM_CLASSES) {
            class_vector[lbl] = 1.0;
        }
    }
    
    // Getters
    const std::vector<double>& Data::getFeatureVector() const {
        return feature_vector;
    }
    
    const std::vector<double>& Data::getClassVector() const {
        return class_vector;
    }
    
    int Data::getLabel() const {
        return label;
    }
    
    const std::string& Data::getFileName() const {
        return file_name;
    }
    
    // Setters
    void Data::setFeatureVector(const std::vector<double>& features) {
        feature_vector = features;
    }
    
    void Data::setClassVector(const std::vector<double>& class_vec) {
        class_vector = class_vec;
    }
    
    void Data::setLabel(int lbl) {
        label = lbl;
        // Actualizar también el vector de clase
        class_vector.assign(NUM_CLASSES, 0.0);
        if (lbl >= 0 && lbl < NUM_CLASSES) {
            class_vector[lbl] = 1.0;
        }
    }
    
    void Data::setFileName(const std::string& filename) {
        file_name = filename;
    }
    
    void Data::appendToFeatureVector(double value) {
        feature_vector.push_back(value);
    }
    
    void Data::setClassVector(int class_index, int num_classes) {
        class_vector.assign(num_classes, 0.0);
        if (class_index >= 0 && class_index < num_classes) {
            class_vector[class_index] = 1.0;
        }
    }
    
    void Data::printData() const {
        std::cout << "=== Data Sample ===" << std::endl;
        std::cout << "File: " << file_name << std::endl;
        std::cout << "Label: " << label << std::endl;
        std::cout << "Class Vector: ";
        for (size_t i = 0; i < class_vector.size(); ++i) {
            std::cout << class_vector[i] << " ";
        }
        std::cout << std::endl;
        
        // Imprimir una representación visual simple de la imagen
        std::cout << "Image preview (28x28):" << std::endl;
        for (int i = 0; i < 28 && i * 28 < static_cast<int>(feature_vector.size()); ++i) {
            for (int j = 0; j < 28 && i * 28 + j < static_cast<int>(feature_vector.size()); ++j) {
                double pixel = feature_vector[i * 28 + j];
                if (pixel > 0.8) std::cout << "█";
                else if (pixel > 0.6) std::cout << "▓";
                else if (pixel > 0.4) std::cout << "▒";
                else if (pixel > 0.2) std::cout << "░";
                else std::cout << " ";
            }
            std::cout << std::endl;
        }
        std::cout << "===================" << std::endl;
    }
    
}

